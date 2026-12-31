cdef class NativeStopSignal:
    cdef volatile int32_t value

    def request(self):
        cc_stop_request(&self.value)

    @property
    def requested(self):
        return bool(cc_stop_load(&self.value))


cdef class NativeTranspositionTable:
    cdef TTRecord* entries
    cdef uint64_t* counters
    cdef uint32_t entry_count
    cdef uint16_t current_generation
    cdef int configured_size_log

    def __cinit__(
        self,
        int size_log=DEFAULT_TT_SIZE_LOG,
    ):
        if size_log < MIN_TT_SIZE_LOG or size_log > MAX_TT_SIZE_LOG:
            raise ValueError(
                "transposition table size log must be between {} and {}".format(
                    MIN_TT_SIZE_LOG,
                    MAX_TT_SIZE_LOG,
                )
            )
        self.entries = NULL
        self.counters = NULL
        self.configured_size_log = size_log
        self.entry_count = <uint32_t>1 << size_log
        self.current_generation = 0
        self.entries = <TTRecord*>calloc(
            self.entry_count,
            sizeof(TTRecord),
        )
        self.counters = <uint64_t*>calloc(3, sizeof(uint64_t))
        if self.entries == NULL or self.counters == NULL:
            free(self.entries)
            free(self.counters)
            self.entries = NULL
            self.counters = NULL
            raise MemoryError()

    def __dealloc__(self):
        free(self.entries)
        free(self.counters)

    @property
    def size_log(self):
        return self.configured_size_log

    @property
    def size(self):
        return self.entry_count

    @property
    def generation(self):
        return self.current_generation

    @property
    def write_attempts(self):
        return int(cc_tt_load_u64(&self.counters[0]))

    @property
    def write_skips(self):
        return int(cc_tt_load_u64(&self.counters[1]))

    @property
    def read_races(self):
        return int(cc_tt_load_u64(&self.counters[2]))

    def clear(self):
        memset(self.entries, 0, self.entry_count * sizeof(TTRecord))
        memset(self.counters, 0, 3 * sizeof(uint64_t))
        self.current_generation = 0

    def begin_search(self):
        self.advance_generation()

    cdef void advance_generation(self) noexcept:
        if self.current_generation >= TT_GENERATION_MAX:
            memset(self.entries, 0, self.entry_count * sizeof(TTRecord))
            self.current_generation = 1
        else:
            self.current_generation += 1


cdef inline bint tt_probe(Search* search, uint64_t key, TTEntry* entry) noexcept nogil:
    cdef int index
    cdef uint64_t version
    cdef uint64_t stored_key
    cdef uint8_t meta
    cdef uint8_t recapture
    cdef int32_t score
    cdef int16_t depth
    cdef uint32_t best_move
    cdef TTRecord* record
    if rule_critical(search):
        return False
    index = <int>(key & search.tt_mask)
    record = &search.tt_entries[index]
    if search.tt_concurrent:
        version = cc_tt_load_acquire_u64(&record.version)
        if version == 0:
            return False
        if version & 1:
            search.tt_read_races += 1
            return False
        stored_key = cc_tt_load_u64(&record.key)
        meta = cc_tt_load_u8(&record.meta)
        depth = cc_tt_load_i16(&record.depth)
        recapture = cc_tt_load_u8(&record.recapture)
        score = cc_tt_load_i32(&record.score)
        best_move = cc_tt_load_u32(&record.move)
        if cc_tt_load_acquire_u64(&record.version) != version:
            search.tt_read_races += 1
            return False
        if stored_key != key or not (meta & 1):
            return False
    else:
        meta = record.meta
        if not (meta & 1) or record.key != key:
            return False
        score = record.score
        depth = record.depth
        best_move = record.move
        recapture = record.recapture
    entry.key = key
    entry.score = score
    entry.depth = depth
    entry.bound = (meta >> 1) & 3
    entry.extensions_left = (meta >> 3) & 1
    entry.rule_dependent = (meta >> 4) & 1
    entry.best_move = best_move
    entry.recapture_square = recapture
    if entry.recapture_square == 255:
        entry.recapture_square = NO_SQUARE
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
    bint rule_dependent,
) noexcept nogil:
    cdef int index
    cdef uint8_t meta
    cdef int old_depth
    cdef int old_extensions
    cdef int old_bound
    cdef uint16_t old_generation
    cdef bint same_key
    cdef uint64_t version
    cdef uint64_t next_version
    cdef TTRecord* record
    if rule_critical(search):
        return
    index = <int>(search.board.hash & search.tt_mask)
    record = &search.tt_entries[index]
    same_key = False
    old_depth = 0
    old_extensions = 0
    old_generation = 0
    if search.tt_concurrent:
        search.tt_write_attempts += 1
        version = cc_tt_load_acquire_u64(&record.version)
        if version & 1:
            search.tt_write_skips += 1
            return
        if not cc_tt_claim_version(&record.version, version):
            search.tt_write_skips += 1
            return
        next_version = version + 1
    else:
        version = cc_tt_load_u64(&record.version)
        next_version = version + 1
    meta = record.meta
    if meta & 1:
        same_key = record.key == search.board.hash
        old_depth = record.depth
        old_generation = record.age
    if meta & 1:
        old_extensions = (meta >> 3) & 1
        if old_generation == search.tt_generation or same_key:
            if old_depth > depth or (
                old_depth == depth
                and old_extensions > extensions_left
            ):
                if search.tt_concurrent:
                    cc_tt_store_release_u64(
                        &record.version,
                        next_version + 1,
                    )
                return
            if (
                same_key
                and old_depth == depth
                and old_extensions == extensions_left
            ):
                old_bound = (meta >> 1) & 3
                if old_bound == TT_EXACT and bound != TT_EXACT:
                    if search.tt_concurrent:
                        cc_tt_store_release_u64(
                            &record.version,
                            next_version + 1,
                        )
                    return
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
        | ((<uint8_t>extensions_left & 1) << 3)
        | ((<uint8_t>rule_dependent & 1) << 4),
    )
    if search.tt_concurrent:
        cc_tt_store_release_u64(&record.version, next_version + 1)
    else:
        cc_tt_store_u64(&record.version, next_version + 1)
