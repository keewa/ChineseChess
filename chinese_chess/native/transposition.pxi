cdef class NativeRootBound:
    cdef int64_t value

    def __cinit__(self, int64_t initial=-2000000):
        self.value = initial

    @property
    def score(self):
        return int(cc_bound_load(&self.value))


cdef class NativeHistoryState:
    cdef int32_t scores[PIECE_TYPE_COUNT * SQUARE_COUNT]
    cdef int decay_shift

    def __cinit__(self, int decay_shift=1):
        self.decay_shift = decay_shift
        memset(self.scores, 0, sizeof(self.scores))

    def set_decay_shift(self, int value):
        self.decay_shift = value

    def clear(self):
        memset(self.scores, 0, sizeof(self.scores))


cdef class NativeTranspositionTable:
    cdef TTRecord* entries
    cdef TTPrivateRecord* private_entries
    cdef bint shared
    cdef uint32_t entry_count
    cdef uint16_t current_generation
    cdef int configured_size_log

    def __cinit__(
        self,
        int size_log=DEFAULT_TT_SIZE_LOG,
        bint shared=False,
    ):
        if size_log < MIN_TT_SIZE_LOG or size_log > MAX_TT_SIZE_LOG:
            raise ValueError(
                "transposition table size log must be between {} and {}".format(
                    MIN_TT_SIZE_LOG,
                    MAX_TT_SIZE_LOG,
                )
            )
        self.entries = NULL
        self.private_entries = NULL
        self.shared = shared
        self.configured_size_log = size_log
        self.entry_count = <uint32_t>1 << size_log
        self.current_generation = 0
        if shared:
            self.entries = <TTRecord*>calloc(
                self.entry_count,
                sizeof(TTRecord),
            )
        else:
            self.private_entries = <TTPrivateRecord*>calloc(
                self.entry_count,
                sizeof(TTPrivateRecord),
            )
        if (shared and self.entries == NULL) or (
            not shared and self.private_entries == NULL
        ):
            free(self.entries)
            free(self.private_entries)
            self.entries = NULL
            self.private_entries = NULL
            raise MemoryError()

    def __dealloc__(self):
        free(self.entries)
        free(self.private_entries)

    @property
    def size_log(self):
        return self.configured_size_log

    @property
    def size(self):
        return self.entry_count

    @property
    def generation(self):
        return self.current_generation

    def clear(self):
        if self.entries != NULL:
            memset(self.entries, 0, self.entry_count * sizeof(TTRecord))
        else:
            memset(
                self.private_entries,
                0,
                self.entry_count * sizeof(TTPrivateRecord),
            )
        self.current_generation = 0

    cdef void advance_generation(self) noexcept:
        if self.current_generation >= TT_GENERATION_MAX:
            if self.entries != NULL:
                memset(self.entries, 0, self.entry_count * sizeof(TTRecord))
            else:
                memset(
                    self.private_entries,
                    0,
                    self.entry_count * sizeof(TTPrivateRecord),
                )
            self.current_generation = 1
        else:
            self.current_generation += 1


cdef inline bint tt_probe(Search* search, uint64_t key, TTEntry* entry) noexcept nogil:
    cdef int index
    cdef uint8_t meta
    cdef uint8_t recapture
    cdef int32_t score
    cdef int16_t depth
    cdef uint32_t best_move
    cdef TTRecord* record
    cdef TTPrivateRecord* private_record
    if rule_critical(search):
        return False
    index = <int>(key & search.tt_mask)
    if search.tt_entries != NULL:
        record = &search.tt_entries[index]
        meta = record.meta
        if not (meta & 1) or record.key != key:
            return False
        score = record.score
        depth = record.depth
        best_move = record.move
        recapture = record.recapture
    else:
        private_record = &search.tt_private_entries[index]
        meta = private_record.meta
        if not (meta & 1) or private_record.key != key:
            return False
        score = private_record.score
        depth = private_record.depth
        best_move = private_record.move
        recapture = private_record.recapture
    entry.key = key
    entry.score = score
    entry.depth = depth
    entry.bound = (meta >> 1) & 3
    entry.extensions_left = (meta >> 3) & 1
    entry.best_move = best_move
    entry.recapture_square = recapture
    if entry.recapture_square == 255:
        entry.recapture_square = NO_SQUARE
    return True


cdef inline bint tt_probe_peer(
    Search* search,
    int peer_index,
    uint64_t key,
    TTEntry* entry,
) noexcept nogil:
    cdef int index
    cdef uint64_t version
    cdef uint8_t meta
    cdef uint64_t stored_key
    cdef uint8_t recapture
    cdef TTRecord* record
    if not search.has_peer_table:
        return False
    search.peer_tt_probes += 1
    if rule_critical(search):
        return False
    index = <int>(key & search.peer_tt_masks[peer_index])
    record = &search.peer_tt_entries[peer_index][index]
    stored_key = cc_tt_load_u64(&record.key)
    if stored_key != key:
        return False
    search.peer_tt_key_matches += 1
    version = cc_tt_load_acquire_u64(&record.version)
    if version == 0:
        return False
    if version & 1:
        search.peer_tt_races += 1
        return False
    stored_key = cc_tt_load_u64(&record.key)
    meta = cc_tt_load_u8(&record.meta)
    entry.depth = cc_tt_load_i16(&record.depth)
    recapture = cc_tt_load_u8(&record.recapture)
    entry.score = cc_tt_load_i32(&record.score)
    entry.best_move = cc_tt_load_u32(&record.move)
    if (
        cc_tt_load_acquire_u64(&record.version)
        != version
    ):
        search.peer_tt_races += 1
        return False
    if (
        stored_key != key
        or not (meta & 1)
    ):
        return False
    entry.key = key
    entry.bound = (meta >> 1) & 3
    entry.extensions_left = (meta >> 3) & 1
    entry.recapture_square = (
        NO_SQUARE if recapture == 255 else <int>recapture
    )
    search.peer_tt_valid += 1
    return True


cdef inline void tt_store(
    Search* search,
    int32_t depth,
    int32_t score,
    int32_t bound,
    int32_t best_move,
    int ply,
    int extensions_left,
    int recapture_square,
) noexcept nogil:
    cdef int index
    cdef uint8_t meta
    cdef int old_depth
    cdef int old_extensions
    cdef int old_bound
    cdef uint16_t old_generation
    cdef bint same_key
    cdef uint64_t next_version
    cdef TTRecord* record
    cdef TTPrivateRecord* private_record
    if rule_critical(search):
        return
    index = <int>(search.board.hash & search.tt_mask)
    record = NULL
    private_record = NULL
    same_key = False
    old_depth = 0
    old_extensions = 0
    old_generation = 0
    if search.tt_entries != NULL:
        record = &search.tt_entries[index]
        meta = record.meta
        if meta & 1:
            same_key = record.key == search.board.hash
            old_depth = record.depth
            old_generation = record.age
    else:
        private_record = &search.tt_private_entries[index]
        meta = private_record.meta
        if meta & 1:
            same_key = private_record.key == search.board.hash
            old_depth = private_record.depth
            old_generation = private_record.age
    if meta & 1:
        old_extensions = (meta >> 3) & 1
        if old_generation == search.tt_generation or same_key:
            if old_depth > depth or (
                old_depth == depth
                and old_extensions > extensions_left
            ):
                return
            if (
                same_key
                and old_depth == depth
                and old_extensions == extensions_left
            ):
                old_bound = (meta >> 1) & 3
                if old_bound == TT_EXACT and bound != TT_EXACT:
                    return
    if search.tt_versioned:
        next_version = cc_tt_load_u64(&record.version) + 1
        cc_tt_store_release_u64(&record.version, next_version)
        cc_tt_store_u64(&record.key, search.board.hash)
        cc_tt_store_i32(
            &record.score,
            score_to_table(score, ply),
        )
        cc_tt_store_i16(&record.depth, <int16_t>depth)
        cc_tt_store_u32(
            &record.move,
            (<uint32_t>best_move) if best_move >= 0 else 0xFFFFFFFF,
        )
        cc_tt_store_u8(
            &record.recapture,
            (<uint8_t>recapture_square) if recapture_square >= 0 else 255,
        )
        cc_tt_store_u16(&record.age, search.tt_generation)
        cc_tt_store_u8(
            &record.meta,
            1
            | ((<uint8_t>bound & 3) << 1)
            | ((<uint8_t>extensions_left & 1) << 3),
        )
        cc_tt_store_release_u64(&record.version, next_version + 1)
    elif record != NULL:
        record.key = search.board.hash
        record.score = score_to_table(score, ply)
        record.depth = <int16_t>depth
        record.move = (<uint32_t>best_move if best_move >= 0 else 0xFFFFFFFF)
        record.recapture = (
            <uint8_t>recapture_square if recapture_square >= 0 else 255
        )
        record.age = search.tt_generation
        record.meta = (
            1
            | ((<uint8_t>bound & 3) << 1)
            | ((<uint8_t>extensions_left & 1) << 3)
        )
    else:
        private_record.key = search.board.hash
        private_record.score = score_to_table(score, ply)
        private_record.depth = <int16_t>depth
        private_record.move = (
            <uint32_t>best_move if best_move >= 0 else 0xFFFFFFFF
        )
        private_record.recapture = (
            <uint8_t>recapture_square if recapture_square >= 0 else 255
        )
        private_record.age = search.tt_generation
        private_record.meta = (
            1
            | ((<uint8_t>bound & 3) << 1)
            | ((<uint8_t>extensions_left & 1) << 3)
        )
