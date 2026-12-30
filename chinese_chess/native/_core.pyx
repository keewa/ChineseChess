# cython: language_level=3

include "common.pxi"

include "board.pxi"

include "rules.pxi"

include "nnue.pxi"

cdef class NativeRootBound:
    cdef int64_t value

    def __cinit__(self, int64_t initial=-2000000):
        self.value = initial

    @property
    def score(self):
        return int(cc_bound_load(&self.value))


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



cdef inline void clear_pv(Search* search, int ply) noexcept nogil:
    search.pv_len[ply] = 0


cdef inline void update_pv(Search* search, int ply, int32_t move) noexcept nogil:
    cdef int child_len = search.pv_len[ply + 1]
    cdef int index
    search.pv[ply][0] = move
    for index in range(child_len):
        search.pv[ply][index + 1] = search.pv[ply + 1][index]
    search.pv_len[ply] = child_len + 1


cdef inline bint check_stop_nogil(Search* search) noexcept nogil:
    cdef PyObject* result
    cdef double now
    cdef int truth

    if search.node_limit >= 0 and search.nodes >= search.node_limit:
        search.stopped = 1
        return False
    if (
        (search.has_deadline or search.stop_callback != NULL)
        and (
            search.node_limit >= 0
            or (search.nodes & 255) == 0
        )
    ):
        with gil:
            if search.has_deadline:
                result = PyObject_CallNoArgs(search.perf_counter_func)
                if result == NULL:
                    PyErr_Clear()
                    search.callback_error = 1
                    search.stopped = 1
                else:
                    now = PyFloat_AsDouble(result)
                    Py_DECREF(result)
                    if now >= search.deadline:
                        search.stopped = 1
            if not search.stopped and search.stop_callback != NULL:
                result = PyObject_CallNoArgs(search.stop_callback)
                if result == NULL:
                    PyErr_Clear()
                    search.callback_error = 1
                    search.stopped = 1
                else:
                    truth = PyObject_IsTrue(result)
                    Py_DECREF(result)
                    if truth < 0:
                        PyErr_Clear()
                        search.callback_error = 1
                        search.stopped = 1
                    elif truth:
                        search.stopped = 1
        return not search.stopped
    return True


cdef inline int32_t score_from_table(int32_t score, int ply) noexcept nogil:
    if score >= MATE_DISTANCE_THRESHOLD:
        return score - ply
    if score <= -MATE_DISTANCE_THRESHOLD:
        return score + ply
    return score


cdef inline int32_t score_to_table(int32_t score, int ply) noexcept nogil:
    if score >= MATE_DISTANCE_THRESHOLD:
        return score + ply
    if score <= -MATE_DISTANCE_THRESHOLD:
        return score - ply
    return score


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


cdef inline int32_t move_score(
    Search* search,
    int32_t move,
    int ply,
    int32_t root_best,
    int32_t tt_move,
) noexcept nogil:
    cdef int to_square = move_to(move)
    cdef int captured = search.board.square_piece[to_square]
    cdef int piece = move_piece(move)
    if move == root_best:
        return ROOT_MOVE_BONUS
    if move == tt_move:
        return TT_MOVE_BONUS
    if captured >= 0:
        return (
            CAPTURE_BONUS
            + PIECE_VALUE[captured % PIECES_PER_SIDE] * 10
            - PIECE_VALUE[piece % PIECES_PER_SIDE]
        )
    if move == search.killers[ply][0]:
        return KILLER_BONUS_0
    if move == search.killers[ply][1]:
        return KILLER_BONUS_1
    return search.history_scores[
        piece * SQUARE_COUNT + to_square
    ]


cdef int order_moves(
    Search* search,
    int32_t* moves,
    int count,
    int ply,
    int32_t root_best,
    int32_t tt_move,
) noexcept nogil:
    cdef int32_t scores[MAX_MOVES]
    cdef int32_t move
    cdef int32_t score
    cdef int32_t temp_move
    cdef int32_t temp_score
    cdef int index
    cdef int current
    for index in range(count):
        scores[index] = move_score(
            search,
            moves[index],
            ply,
            root_best,
            tt_move,
        )
    for index in range(1, count):
        move = moves[index]
        score = scores[index]
        current = index
        while current > 0 and score > scores[current - 1]:
            moves[current] = moves[current - 1]
            scores[current] = scores[current - 1]
            current -= 1
        moves[current] = move
        scores[current] = score
    return count


cdef void record_cutoff(
    Search* search,
    int32_t move,
    int depth,
    int ply,
) noexcept nogil:
    cdef int to_square = move_to(move)
    cdef int piece = move_piece(move)
    cdef int history_index
    cdef int value
    if search.board.square_piece[to_square] >= 0:
        return
    if move != search.killers[ply][0]:
        search.killers[ply][1] = search.killers[ply][0]
        search.killers[ply][0] = move
    history_index = piece * SQUARE_COUNT + to_square
    value = search.history_scores[history_index] + depth * depth
    if value > MAX_HISTORY_SCORE:
        value = MAX_HISTORY_SCORE
    search.history_scores[history_index] = value


cdef inline bint has_legal_move(
    Search* search,
    int32_t* moves,
    int count,
) noexcept nogil:
    cdef int index
    cdef int moving_color = search.board.side
    cdef int enemy_king_square = king_square(&search.board, moving_color ^ 1)
    cdef Undo undo
    for index in range(count):
        if move_to(moves[index]) == enemy_king_square:
            continue
        make_move(&search.board, moves[index], &undo)
        if not is_in_check(&search.board, moving_color):
            unmake_move(&search.board, &undo)
            return True
        unmake_move(&search.board, &undo)
    return False


cdef inline bint has_any_legal_move(Search* search) noexcept nogil:
    cdef int32_t moves[MAX_MOVES]
    cdef int count = generate_moves(search, moves, False)
    return has_legal_move(search, moves, count)


cdef inline bint can_null_move(
    Search* search,
    int depth,
    int32_t beta,
    bint previous_was_null,
) noexcept nogil:
    cdef int base
    if depth < NULL_MOVE_MIN_DEPTH:
        return False
    if previous_was_null:
        return False
    if rule_critical(search):
        return False
    if beta <= -MATE_DISTANCE_THRESHOLD or beta >= MATE_DISTANCE_THRESHOLD:
        return False
    if is_in_check(&search.board, search.board.side):
        return False
    base = search.board.side * PIECES_PER_SIDE
    return (
        search.board.pieces[base + HORSE][0]
        | search.board.pieces[base + ROOK][0]
        | search.board.pieces[base + CANNON][0]
        | search.board.pieces[base + HORSE][1]
        | search.board.pieces[base + ROOK][1]
        | search.board.pieces[base + CANNON][1]
    ) != 0


cdef int32_t quiescence(
    Search* search,
    int32_t alpha,
    int32_t beta,
    int ply,
    int quiescence_ply,
    int cycle_len,
) noexcept nogil:
    cdef int32_t moves[MAX_MOVES]
    cdef int move_count
    cdef int index
    cdef int moving_color
    cdef int enemy_king_square
    cdef int in_check
    cdef int next_cycle_len
    cdef int32_t best_score
    cdef int32_t score
    cdef int32_t child_score
    cdef int32_t move
    cdef Undo undo
    cdef bint legal_move_found = False
    cdef int path_index

    if ply >= MAX_PLY or cycle_len >= MAX_PLY:
        search.overflow = 1
        return 0
    search.nodes += 1
    if not check_stop_nogil(search):
        return 0
    clear_pv(search, ply)
    in_check = is_in_check(&search.board, search.board.side)
    if quiescence_ply >= MAX_QUIESCENCE_PLY and not in_check:
        return evaluate_board(&search.board)
    next_cycle_len = cycle_len
    if quiescence_ply >= MAX_QUIESCENCE_PLY:
        for path_index in range(cycle_len):
            if search.cycle_path[path_index] == search.board.hash:
                return 0
        search.cycle_path[cycle_len] = search.board.hash
        next_cycle_len = cycle_len + 1

    best_score = -INFINITY
    if not in_check:
        best_score = evaluate_board(&search.board)
        if best_score >= beta:
            return best_score
        if best_score > alpha:
            alpha = best_score
        move_count = generate_moves(search, moves, True)
    else:
        move_count = generate_moves(search, moves, False)
    if search.overflow:
        return 0
    order_moves(search, moves, move_count, ply, NO_MOVE, NO_MOVE)
    moving_color = search.board.side
    enemy_king_square = king_square(&search.board, moving_color ^ 1)
    for index in range(move_count):
        move = moves[index]
        if move_to(move) == enemy_king_square:
            continue
        make_move(&search.board, move, &undo)
        if is_in_check(&search.board, moving_color):
            unmake_move(&search.board, &undo)
            continue
        legal_move_found = True
        child_score = quiescence(
            search,
            -beta,
            -alpha,
            ply + 1,
            quiescence_ply + 1,
            next_cycle_len,
        )
        score = -child_score
        if search.stopped or search.overflow:
            unmake_move(&search.board, &undo)
            return 0
        if score > best_score:
            best_score = score
            update_pv(search, ply, move)
        unmake_move(&search.board, &undo)
        if score > alpha:
            alpha = score
        if alpha >= beta:
            record_cutoff(search, move, 1, ply)
            break

    if in_check and not legal_move_found:
        clear_pv(search, ply)
        return -MATE_SCORE + ply
    return best_score


cdef int32_t negamax(
    Search* search,
    int depth,
    int32_t alpha,
    int32_t beta,
    int ply,
    int32_t root_best,
    int extensions_left,
    int in_check,
    int recapture_square,
    bint previous_was_null,
) noexcept nogil:
    cdef int32_t moves[MAX_MOVES]
    cdef int move_count
    cdef int index
    cdef int32_t original_alpha
    cdef bint zero_window
    cdef TTEntry entry
    cdef TTEntry peer_entry
    cdef bint has_entry
    cdef bint has_peer_entry
    cdef int32_t tt_move = NO_MOVE
    cdef int32_t score
    cdef int32_t child_score
    cdef int32_t best_score
    cdef int32_t move
    cdef int32_t best_move = NO_MOVE
    cdef int node_in_check
    cdef int moving_color
    cdef int enemy_king_square
    cdef int legal_move_found = 0
    cdef int searched_moves = 0
    cdef int move_index
    cdef int peer_index
    cdef int gives_check
    cdef int immediate_recapture
    cdef int child_depth
    cdef int child_extensions
    cdef int child_recapture
    cdef bint can_reduce
    cdef bint first_legal_move
    cdef Undo undo
    cdef int32_t rule_score
    cdef bint node_rule_critical
    cdef int32_t filtered_moves[MAX_MOVES]
    cdef int filtered_count
    cdef int allowed_index
    cdef bint move_allowed
    cdef int64_t shared_bound

    if ply >= MAX_PLY:
        search.overflow = 1
        return 0
    search.nodes += 1
    if not check_stop_nogil(search):
        return 0
    clear_pv(search, ply)
    rule_score = rule_result(search, ply)
    if rule_score != INFINITY + 1:
        return rule_score
    if depth == 0:
        return quiescence(search, alpha, beta, ply, 0, 0)

    original_alpha = alpha
    zero_window = beta - alpha == 1
    has_entry = False
    if not (ply == 0 and search.root_move_count > 0):
        has_entry = tt_probe(search, search.board.hash, &entry)
    if has_entry:
        tt_move = (
            <int32_t>entry.best_move
            if entry.best_move != <uint32_t>0xFFFFFFFF
            else NO_MOVE
        )
        if (
            entry.depth >= depth
            and entry.extensions_left == extensions_left
            and entry.recapture_square == recapture_square
            and zero_window
        ):
            score = score_from_table(entry.score, ply)
            if entry.bound == TT_EXACT:
                return score
            if entry.bound == TT_LOWER and score >= beta:
                return score
            if entry.bound == TT_UPPER and score <= alpha:
                return score

    has_peer_entry = False
    if (
        search.has_peer_table
        and (not has_entry or entry.depth < depth)
        and not (ply == 0 and search.root_move_count > 0)
    ):
        for peer_index in range(search.peer_table_count):
            if tt_probe_peer(
                search,
                peer_index,
                search.board.hash,
                &peer_entry,
            ):
                has_peer_entry = True
                if peer_index > 0:
                    search.peer_fallback_valid += 1
                break
    if has_peer_entry:
        if (
            zero_window
            and peer_entry.depth >= depth
            and peer_entry.extensions_left == extensions_left
            and peer_entry.recapture_square == recapture_square
        ):
            score = score_from_table(peer_entry.score, ply)
            if peer_entry.bound == TT_EXACT:
                search.peer_tt_cutoffs += 1
                if peer_index > 0:
                    search.peer_fallback_cutoffs += 1
                return score
            if peer_entry.bound == TT_LOWER and score >= beta:
                search.peer_tt_cutoffs += 1
                if peer_index > 0:
                    search.peer_fallback_cutoffs += 1
                return score
            if peer_entry.bound == TT_UPPER and score <= alpha:
                search.peer_tt_cutoffs += 1
                if peer_index > 0:
                    search.peer_fallback_cutoffs += 1
                return score
        if (
            (not has_entry or peer_entry.depth > entry.depth)
            and peer_entry.best_move != <uint32_t>0xFFFFFFFF
        ):
            tt_move = <int32_t>peer_entry.best_move
            search.peer_tt_moves += 1

    move_count = generate_moves(search, moves, False)
    if search.overflow:
        return 0
    if ply == 0 and search.root_move_count > 0:
        filtered_count = 0
        for index in range(move_count):
            move = moves[index]
            move_allowed = False
            for allowed_index in range(search.root_move_count):
                if move == search.root_moves[allowed_index]:
                    move_allowed = True
                    break
            if move_allowed:
                filtered_moves[filtered_count] = move
                filtered_count += 1
        move_count = filtered_count
        for index in range(move_count):
            moves[index] = filtered_moves[index]
    if move_count == 0:
        return -MATE_SCORE + ply

    if can_null_move(search, depth, beta, previous_was_null):
        if not has_legal_move(search, moves, move_count):
            return -MATE_SCORE + ply
        moving_color = search.board.side
        make_null(&search.board, &undo)
        history_record_null(search, moving_color)
        child_score = negamax(
            search,
            depth - 1 - NULL_MOVE_REDUCTION,
            -beta,
            -beta + 1,
            ply + 1,
            NO_MOVE,
            extensions_left,
            0,
            NO_SQUARE,
            True,
        )
        history_pop(search)
        unmake_null(&search.board, &undo)
        if search.stopped or search.overflow:
            return 0
        score = -child_score
        if score >= beta:
            tt_store(
                search,
                depth,
                score,
                TT_LOWER,
                NO_MOVE,
                ply,
                extensions_left,
                NO_SQUARE,
            )
            return score

    if in_check < 0:
        node_in_check = is_in_check(&search.board, search.board.side)
    else:
        node_in_check = in_check
    node_rule_critical = rule_critical(search)
    order_moves(search, moves, move_count, ply, root_best, tt_move)

    best_score = -INFINITY
    best_move = NO_MOVE
    moving_color = search.board.side
    enemy_king_square = king_square(&search.board, moving_color ^ 1)

    for index in range(move_count):
        move = moves[index]
        if move_to(move) == enemy_king_square:
            continue
        if (
            ply == 0
            and search.root_bound != NULL
            and depth == search.root_bound_depth
        ):
            shared_bound = cc_bound_load(search.root_bound)
            if shared_bound > alpha:
                alpha = <int32_t>shared_bound
        make_move(&search.board, move, &undo)
        if is_in_check(&search.board, moving_color):
            unmake_move(&search.board, &undo)
            continue
        first_legal_move = searched_moves == 0
        move_index = searched_moves
        legal_move_found = 1
        searched_moves += 1
        gives_check = is_in_check(&search.board, search.board.side)
        history_record_move(
            search,
            move,
            moving_color,
            undo.captured,
            gives_check,
        )
        immediate_recapture = (
            recapture_square >= 0
            and undo.captured >= 0
            and move_to(move) == recapture_square
        )
        if (gives_check or immediate_recapture) and extensions_left > 0:
            child_depth = depth
            child_extensions = extensions_left - 1
        else:
            child_depth = depth - 1
            child_extensions = extensions_left
        if undo.captured >= 0:
            child_recapture = move_to(move)
        else:
            child_recapture = NO_SQUARE
        can_reduce = (
            not first_legal_move
            and ply > 0
            and zero_window
            and depth >= LATE_MOVE_REDUCTION_MIN_DEPTH
            and move_index >= LATE_MOVE_REDUCTION_MIN_INDEX
            and not node_in_check
            and not gives_check
            and undo.captured < 0
            and not node_rule_critical
            and move != tt_move
            and move != search.killers[ply][0]
            and move != search.killers[ply][1]
        )
        if can_reduce:
            child_score = negamax(
                search,
                child_depth - LATE_MOVE_REDUCTION_PLIES,
                -alpha - 1,
                -alpha,
                ply + 1,
                NO_MOVE,
                child_extensions,
                gives_check,
                child_recapture,
                False,
            )
            score = -child_score
            if search.stopped or search.overflow:
                history_pop(search)
                unmake_move(&search.board, &undo)
                return 0
            if score > alpha:
                child_score = negamax(
                    search,
                    child_depth,
                    -beta,
                    -alpha,
                    ply + 1,
                    NO_MOVE,
                    child_extensions,
                    gives_check,
                    child_recapture,
                    False,
                )
                score = -child_score
        elif first_legal_move:
            child_score = negamax(
                search,
                child_depth,
                -beta,
                -alpha,
                ply + 1,
                NO_MOVE,
                child_extensions,
                gives_check,
                child_recapture,
                False,
            )
            score = -child_score
        else:
            child_score = negamax(
                search,
                child_depth,
                -alpha - 1,
                -alpha,
                ply + 1,
                NO_MOVE,
                child_extensions,
                gives_check,
                child_recapture,
                False,
            )
            score = -child_score
            if search.stopped or search.overflow:
                history_pop(search)
                unmake_move(&search.board, &undo)
                return 0
            if alpha < score < beta:
                child_score = negamax(
                    search,
                    child_depth,
                    -beta,
                    -alpha,
                    ply + 1,
                    NO_MOVE,
                    child_extensions,
                    gives_check,
                    child_recapture,
                    False,
                )
                score = -child_score

        if search.stopped or search.overflow:
            history_pop(search)
            unmake_move(&search.board, &undo)
            return 0
        if score > best_score:
            best_score = score
            best_move = move
            update_pv(search, ply, move)
        history_pop(search)
        unmake_move(&search.board, &undo)
        if score > alpha:
            alpha = score
            if (
                ply == 0
                and search.root_bound != NULL
                and depth == search.root_bound_depth
            ):
                if cc_bound_raise(search.root_bound, score):
                    search.root_improved = 1
        if alpha >= beta:
            record_cutoff(search, move, depth, ply)
            break

    if not legal_move_found:
        clear_pv(search, ply)
        return -MATE_SCORE + ply

    if best_score >= beta:
        bound = TT_LOWER
    elif best_score <= original_alpha:
        bound = TT_UPPER
    else:
        bound = TT_EXACT
    if not (ply == 0 and search.root_move_count > 0):
        tt_store(
            search,
            depth,
            best_score,
            bound,
            best_move,
            ply,
            extensions_left,
            recapture_square,
        )
    return best_score


cdef int32_t legal_fallback(Search* search) noexcept nogil:
    cdef int32_t moves[MAX_MOVES]
    cdef int count = generate_moves(search, moves, False)
    cdef int index
    cdef int moving_color = search.board.side
    cdef int enemy_king_square = king_square(&search.board, moving_color ^ 1)
    cdef Undo undo
    cdef int allowed_index
    cdef bint move_allowed
    for index in range(count):
        if move_to(moves[index]) == enemy_king_square:
            continue
        if search.root_move_count > 0:
            move_allowed = False
            for allowed_index in range(search.root_move_count):
                if moves[index] == search.root_moves[allowed_index]:
                    move_allowed = True
                    break
            if not move_allowed:
                continue
        make_move(&search.board, moves[index], &undo)
        if not is_in_check(&search.board, moving_color):
            unmake_move(&search.board, &undo)
            return moves[index]
        unmake_move(&search.board, &undo)
    return NO_MOVE


cdef object decode_move(int32_t move):
    if move < 0:
        return None
    return Move(move_from(move), move_to(move), move_piece(move))


cdef object decode_pv(Search* search, int ply):
    cdef int length = search.pv_len[ply]
    cdef int index
    values = []
    for index in range(length):
        values.append(decode_move(search.pv[ply][index]))
    return tuple(values)


def search_native(
    object position,
    int max_depth,
    object rule_history=None,
    object node_limit=None,
    object deadline=None,
    object stop_requested=None,
    object on_iteration=None,
    object nnue_model=None,
    object mate_policy="shortest",
    object profile_nnue=False,
    object transposition_table=None,
    object transposition_size_log=None,
    object natural_limit_enabled=True,
    object root_moves=None,
    object root_bound=None,
    object profile_root=False,
    object peer_transposition_tables=None,
    object publish_versions=False,
):
    cdef Search* search
    cdef NativeTranspositionTable table
    cdef NativeTranspositionTable peer_table
    cdef NativeRootBound root_bound_owner
    cdef int active_tt_log
    cdef int index
    cdef int ply
    cdef int depth
    cdef int64_t nodes_before
    cdef int32_t shortest_win = 0
    cdef int32_t fallback
    cdef int32_t best_move = NO_MOVE
    cdef int32_t score
    cdef int32_t previous_best = NO_MOVE
    cdef int32_t last_score
    cdef bint stopped = False
    cdef int completed_depth = 0
    cdef object pv
    cdef object last_variation = ()
    cdef object iterations = []
    cdef int root_move_index
    cdef int root_move_count
    cdef int peer_table_count = 0

    if mate_policy not in ("first", "shortest"):
        raise ValueError("unknown mate policy: {}".format(mate_policy))
    if transposition_table is None:
        table = NativeTranspositionTable()
    elif isinstance(transposition_table, NativeTranspositionTable):
        table = <NativeTranspositionTable>transposition_table
    else:
        raise TypeError(
            "transposition_table must be NativeTranspositionTable"
        )
    if transposition_size_log is None:
        active_tt_log = table.configured_size_log
    else:
        active_tt_log = int(transposition_size_log)
    if (
        active_tt_log < MIN_TT_SIZE_LOG
        or active_tt_log > table.configured_size_log
    ):
        raise ValueError(
            "active transposition size log must be between {} and {}".format(
                MIN_TT_SIZE_LOG,
                table.configured_size_log,
            )
        )
    table.advance_generation()
    search = <Search*>calloc(1, sizeof(Search))
    if search == NULL:
        raise MemoryError()
    search.tt_entries = table.entries
    search.tt_private_entries = table.private_entries
    search.tt_mask = (<uint32_t>1 << active_tt_log) - 1
    search.tt_generation = table.current_generation
    if publish_versions and not table.shared:
        free(search)
        raise ValueError(
            "publish_versions requires a shared transposition table"
        )
    search.tt_versioned = 1 if publish_versions else 0
    search.natural_limit_enabled = 1 if natural_limit_enabled else 0
    search.has_peer_table = False
    if peer_transposition_tables is not None:
        for peer_item in peer_transposition_tables:
            if peer_table_count >= MAX_PEER_TABLES:
                free(search)
                raise ValueError("too many peer transposition tables")
            if not isinstance(peer_item, NativeTranspositionTable):
                free(search)
                raise TypeError(
                    "peer_transposition_tables must contain "
                    "NativeTranspositionTable"
                )
            peer_table = <NativeTranspositionTable>peer_item
            if not peer_table.shared:
                free(search)
                raise ValueError(
                    "peer_transposition_tables must be shared"
                )
            search.peer_tt_entries[peer_table_count] = peer_table.entries
            search.peer_tt_masks[peer_table_count] = (
                (<uint32_t>1 << peer_table.configured_size_log) - 1
            )
            peer_table_count += 1
    search.peer_table_count = peer_table_count
    search.has_peer_table = peer_table_count > 0
    search.peer_tt_probes = 0
    search.peer_tt_key_matches = 0
    search.peer_tt_valid = 0
    search.peer_tt_moves = 0
    search.peer_tt_cutoffs = 0
    search.peer_tt_races = 0
    search.peer_fallback_valid = 0
    search.peer_fallback_cutoffs = 0
    search.root_bound = NULL
    search.root_bound_depth = max_depth
    search.root_improved = False
    if root_bound is not None:
        if not isinstance(root_bound, NativeRootBound):
            raise TypeError("root_bound must be NativeRootBound")
        root_bound_owner = <NativeRootBound>root_bound
        search.root_bound = &root_bound_owner.value
    search.root_move_count = 0
    if root_moves is not None:
        root_move_count = len(root_moves)
        if root_move_count < 1 or root_move_count > MAX_MOVES:
            raise ValueError("root_moves must contain between 1 and MAX_MOVES moves")
        for root_move_index in range(root_move_count):
            move = root_moves[root_move_index]
            search.root_moves[root_move_index] = encode_move(
                move.piece,
                move.from_square,
                move.to_square,
            )
        search.root_move_count = root_move_count

    try:
        initialize_board(&search.board, position)
        if nnue_model is not None:
            nnue_configure(&search.nnue, nnue_model)
            search.board.nnue = &search.nnue
            nnue_refresh(&search.nnue, &search.board)
            search.nnue.flips = 0
            search.nnue.refreshes = 0
        search.node_limit = <int64_t>node_limit if node_limit is not None else -1
        search.has_deadline = deadline is not None
        search.deadline = <double>deadline if deadline is not None else 0.0
        search.stop_callback = (
            <PyObject*>stop_requested
            if stop_requested is not None
            else NULL
        )
        search.perf_counter_func = (
            <PyObject*>_python_perf_counter
            if deadline is not None
            else NULL
        )
        search.callback_error = 0
        search.stopped = 0
        for index in range(PIECE_TYPE_COUNT * SQUARE_COUNT):
            search.history_scores[index] = 0
        for ply in range(MAX_PLY):
            search.killers[ply][0] = NO_MOVE
            search.killers[ply][1] = NO_MOVE
            search.pv_len[ply] = 0
            search.cycle_path[ply] = 0

        fallback = legal_fallback(search)
        if fallback == NO_MOVE:
            return (None, -MATE_SCORE, 0, 0, (), ())
        _initialize_rule_state(search, &search.board, rule_history)

        last_score = evaluate_board(&search.board)
        completed_depth = 0
        for depth in range(1, max_depth + 1):
            if search.stopped or search.overflow:
                break
            if (
                mate_policy == "shortest"
                and shortest_win > 0
                and depth >= shortest_win
            ):
                break
            if node_limit is not None and search.nodes >= search.node_limit:
                break
            if deadline is not None and _python_perf_counter() >= deadline:
                break
            if stop_requested is not None and stop_requested():
                break
            nodes_before = search.nodes
            with nogil:
                score = negamax(
                    search,
                    depth,
                    -INFINITY,
                    INFINITY,
                    0,
                    previous_best,
                    MAX_EXTENSIONS_PER_LINE,
                    -1,
                    NO_SQUARE,
                    False,
                )
            if search.callback_error:
                raise RuntimeError("native search stop callback failed")
            if search.stopped:
                stopped = True
                break
            if search.overflow:
                raise RuntimeError("native search exceeded its internal path limit")
            last_score = score
            pv = decode_pv(search, 0)
            if pv:
                previous_best = encode_move(
                    pv[0].piece,
                    pv[0].from_square,
                    pv[0].to_square,
                )
            last_variation = pv
            best_move = previous_best
            completed_depth = depth
            iterations.append(
                (
                    depth,
                    int(score),
                    int(search.nodes - nodes_before),
                    pv,
                )
            )
            if on_iteration is not None:
                on_iteration(
                    (
                        depth,
                        int(score),
                        int(search.nodes - nodes_before),
                        pv,
                    )
                )
            if mate_policy == "shortest":
                if abs(score) >= MATE_DISTANCE_THRESHOLD and score > 0:
                    shortest_win = MATE_SCORE - abs(score)
                else:
                    shortest_win = 0
            if abs(score) >= MATE_DISTANCE_THRESHOLD:
                if mate_policy == "first":
                    break
            if search.node_limit >= 0 and search.nodes >= search.node_limit:
                stopped = True
                break

        if completed_depth:
            pv = last_variation
        else:
            best_move = fallback
            pv = (decode_move(fallback),)
        if (
            search.root_bound != NULL
            and completed_depth > 0
            and completed_depth < max_depth
            and last_score >= MATE_DISTANCE_THRESHOLD
        ):
            if cc_bound_raise(search.root_bound, last_score):
                search.root_improved = True
        result = (
            decode_move(best_move),
            int(last_score),
            completed_depth,
            int(search.nodes),
            pv,
            tuple(iterations),
        )
        if profile_nnue:
            result += (
                {
                    "orientation_flips": int(search.nnue.flips),
                    "accumulator_refreshes": int(search.nnue.refreshes),
                    "transposition_size": int(search.tt_mask + 1),
                    "transposition_capacity": int(table.entry_count),
                    "transposition_generation": int(
                        table.current_generation
                    ),
                },
            )
        if profile_root:
            result += (
                {
                    "root_improved": bool(search.root_improved),
                    "root_bound": int(
                        cc_bound_load(search.root_bound)
                    )
                    if search.root_bound != NULL
                    else 0,
                    "peer_probes": int(search.peer_tt_probes),
                    "peer_key_matches": int(search.peer_tt_key_matches),
                    "peer_valid": int(search.peer_tt_valid),
                    "peer_moves": int(search.peer_tt_moves),
                    "peer_cutoffs": int(search.peer_tt_cutoffs),
                    "peer_races": int(search.peer_tt_races),
                    "peer_fallback_valid": int(
                        search.peer_fallback_valid
                    ),
                    "peer_fallback_cutoffs": int(
                        search.peer_fallback_cutoffs
                    ),
                },
            )
        return result
    finally:
        free(search.nnue.accumulators)
        free(search.nnue.hidden1)
        free(search.nnue.hidden2)
        free(search.nnue.relation_counts)
        free(search.nnue.relation_before_counts)
        free(search.nnue.relation_pieces)
        free(search.nnue.relation_before_squares)
        free(search.nnue.relation_after_squares)
        free(search.nnue.relation_projection)
        free(search)


def evaluate_native(object position, object nnue_model):
    cdef NNUEState* nnue = <NNUEState*>calloc(1, sizeof(NNUEState))
    cdef Board* board = <Board*>calloc(1, sizeof(Board))
    cdef float raw
    cdef double rounded
    if nnue == NULL or board == NULL:
        free(nnue)
        free(board)
        raise MemoryError()
    try:
        initialize_board(board, position)
        nnue_configure(nnue, nnue_model)
        nnue_refresh(nnue, board)
        raw = nnue_forward(nnue, board, board.side)
        rounded = nearbyint(<double>raw)
        if rounded > NNUE_SCORE_LIMIT:
            return NNUE_SCORE_LIMIT
        if rounded < -NNUE_SCORE_LIMIT:
            return -NNUE_SCORE_LIMIT
        return <int32_t>rounded
    finally:
        free(nnue.accumulators)
        free(nnue.hidden1)
        free(nnue.hidden2)
        free(nnue.relation_counts)
        free(nnue.relation_before_counts)
        free(nnue.relation_pieces)
        free(nnue.relation_before_squares)
        free(nnue.relation_after_squares)
        free(nnue.relation_projection)
        free(board)
        free(nnue)


_initialize_tables()
