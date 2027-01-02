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

    if (
        search.stop_signal != NULL
        and (search.nodes & 255) == 0
        and cc_stop_load(search.stop_signal)
    ):
        search.stopped = 1
        return False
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
    cdef bint tainted = False
    cdef bint child_tainted
    cdef int path_index

    if ply >= MAX_PLY or cycle_len >= MAX_PLY:
        search.overflow = 1
        search.last_tainted = 0
        return 0
    search.nodes += 1
    if not check_stop_nogil(search):
        search.last_tainted = 0
        return 0
    clear_pv(search, ply)
    in_check = is_in_check(&search.board, search.board.side)
    if quiescence_ply >= MAX_QUIESCENCE_PLY and not in_check:
        search.last_tainted = 0
        return evaluate_board(&search.board)
    next_cycle_len = cycle_len
    if quiescence_ply >= MAX_QUIESCENCE_PLY:
        for path_index in range(cycle_len):
            if search.cycle_path[path_index] == search.board.hash:
                search.rule_involved = 1
                search.last_tainted = 1
                return 0
        search.cycle_path[cycle_len] = search.board.hash
        next_cycle_len = cycle_len + 1

    best_score = -INFINITY
    if not in_check:
        best_score = evaluate_board(&search.board)
        if best_score >= beta:
            search.last_tainted = 0
            return best_score
        if best_score > alpha:
            alpha = best_score
        move_count = generate_moves(search, moves, True)
    else:
        move_count = generate_moves(search, moves, False)
    if search.overflow:
        search.last_tainted = 0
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
        child_tainted = search.last_tainted
        if child_tainted:
            tainted = True
        score = -child_score
        if search.stopped or search.overflow:
            unmake_move(&search.board, &undo)
            search.last_tainted = 0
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
        search.last_tainted = 1 if tainted else 0
        return -MATE_SCORE + ply
    search.last_tainted = 1 if tainted else 0
    return best_score


cdef int32_t strategy_card_score(
    Search* search,
    int ply,
) noexcept nogil:
    cdef bint has_card = False
    cdef int card_low
    cdef int card_high
    cdef int card_mid
    cdef StrategyCardEntry card_entry
    cdef int card_gives_check
    cdef int total_pieces
    cdef int moving_color
    cdef int enemy_king_square
    cdef int32_t move
    cdef int32_t rule_score
    cdef Undo undo

    if ply + 1 >= MAX_PLY:
        return INFINITY + 1
    if search.board.phase_pieces > search.strategy_card_max_major:
        return INFINITY + 1
    total_pieces = (
        2
        + search.board.phase_pieces
        + search.board.pawn_count[0]
        + search.board.pawn_count[1]
        + search.board.advisor_count[0]
        + search.board.advisor_count[1]
        + search.board.elephant_count[0]
        + search.board.elephant_count[1]
    )
    if total_pieces > search.strategy_card_max_pieces:
        return INFINITY + 1
    card_low = 0
    card_high = <int>search.strategy_card_count - 1
    while card_low <= card_high:
        card_mid = (card_low + card_high) >> 1
        card_entry = search.strategy_cards[card_mid]
        if card_entry.key == search.board.hash:
            has_card = True
            break
        if card_entry.key < search.board.hash:
            card_low = card_mid + 1
        else:
            card_high = card_mid - 1
    if (
        not has_card
        or search.board.square_piece[card_entry.source] < 0
    ):
        return INFINITY + 1
    move = encode_move(
        search.board.square_piece[card_entry.source],
        card_entry.source,
        card_entry.target,
    )
    moving_color = search.board.side
    enemy_king_square = king_square(&search.board, moving_color ^ 1)
    make_move(&search.board, move, &undo)
    if (
        move_to(move) == enemy_king_square
        or is_in_check(&search.board, moving_color)
    ):
        unmake_move(&search.board, &undo)
        return INFINITY + 1
    card_gives_check = (
        1 if is_in_check(&search.board, search.board.side) else 0
    )
    history_record_move(
        search,
        move,
        moving_color,
        undo.captured,
        card_gives_check,
    )
    clear_pv(search, ply + 1)
    rule_score = rule_result(search, ply + 1)
    history_pop(search)
    unmake_move(&search.board, &undo)
    clear_pv(search, ply)
    search.pv[ply][0] = move
    search.pv_len[ply] = 1
    if rule_score != INFINITY + 1:
        search.rule_involved = 1
        search.last_tainted = 1
        return -rule_score
    search.last_tainted = 0
    if card_entry.result > 0:
        return STRATEGY_WIN_SCORE
    if card_entry.result < 0:
        return STRATEGY_LOSS_SCORE
    return 0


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
    cdef bint has_entry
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
    cdef bint node_tainted
    cdef bint child_tainted

    if ply >= MAX_PLY:
        search.overflow = 1
        search.last_tainted = 0
        return 0
    search.nodes += 1
    if not check_stop_nogil(search):
        search.last_tainted = 0
        return 0
    clear_pv(search, ply)
    rule_score = rule_result(search, ply)
    node_tainted = search.rule_involved and search.path_repeated
    if rule_score != INFINITY + 1:
        search.rule_involved = 1
        search.last_tainted = 1
        return rule_score
    if search.strategy_cards_enabled:
        score = strategy_card_score(search, ply)
        if score != INFINITY + 1:
            return score
    if depth == 0:
        score = quiescence(search, alpha, beta, ply, 0, 0)
        if node_tainted:
            search.last_tainted = 1
        return score

    original_alpha = alpha
    zero_window = beta - alpha == 1
    has_entry = tt_probe(search, search.board.hash, &entry)
    if has_entry:
        tt_move = (
            <int32_t>entry.best_move
            if entry.best_move != <uint32_t>0xFFFFFFFF
            else NO_MOVE
        )
        if (
            not node_tainted
            and not (search.rule_involved and search.path_repeated)
            and not entry.rule_dependent
            and entry.depth >= depth
            and entry.extensions_left == extensions_left
            and entry.recapture_square == recapture_square
            and zero_window
        ):
            score = score_from_table(entry.score, ply)
            if entry.bound == TT_EXACT:
                search.last_tainted = 0
                return score
            if entry.bound == TT_LOWER and score >= beta:
                search.last_tainted = 0
                return score
            if entry.bound == TT_UPPER and score <= alpha:
                search.last_tainted = 0
                return score

    move_count = generate_moves(search, moves, False)
    if search.overflow:
        search.last_tainted = 0
        return 0
    if move_count == 0:
        search.last_tainted = 1 if node_tainted else 0
        return -MATE_SCORE + ply

    if can_null_move(search, depth, beta, previous_was_null):
        if not has_legal_move(search, moves, move_count):
            search.last_tainted = 1 if node_tainted else 0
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
        child_tainted = search.last_tainted
        if child_tainted:
            node_tainted = True
        history_pop(search)
        unmake_null(&search.board, &undo)
        if search.stopped or search.overflow:
            search.last_tainted = 0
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
                node_tainted,
            )
            search.last_tainted = 1 if node_tainted else 0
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
            if search.last_tainted:
                node_tainted = True
            score = -child_score
            if search.stopped or search.overflow:
                history_pop(search)
                unmake_move(&search.board, &undo)
                search.last_tainted = 0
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
                if search.last_tainted:
                    node_tainted = True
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
            if search.last_tainted:
                node_tainted = True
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
            if search.last_tainted:
                node_tainted = True
            score = -child_score
            if search.stopped or search.overflow:
                history_pop(search)
                unmake_move(&search.board, &undo)
                search.last_tainted = 0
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
                if search.last_tainted:
                    node_tainted = True
                score = -child_score

        if search.stopped or search.overflow:
            history_pop(search)
            unmake_move(&search.board, &undo)
            search.last_tainted = 0
            return 0
        if score > best_score:
            best_score = score
            best_move = move
            update_pv(search, ply, move)
        history_pop(search)
        unmake_move(&search.board, &undo)
        if score > alpha:
            alpha = score
        if alpha >= beta:
            record_cutoff(search, move, depth, ply)
            break

    if not legal_move_found:
        clear_pv(search, ply)
        search.last_tainted = 1 if node_tainted else 0
        return -MATE_SCORE + ply

    if best_score >= beta:
        bound = TT_LOWER
    elif best_score <= original_alpha:
        bound = TT_UPPER
    else:
        bound = TT_EXACT
    tt_store(
        search,
        depth,
        best_score,
        bound,
        best_move,
        ply,
        extensions_left,
        recapture_square,
        node_tainted,
    )
    search.last_tainted = 1 if node_tainted else 0
    return best_score


cdef int32_t legal_fallback(Search* search) noexcept nogil:
    cdef int32_t moves[MAX_MOVES]
    cdef int count = generate_moves(search, moves, False)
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
    object strict_check_repetitions=False,
    object strategy_cards=None,
    object advance_tt_generation=True,
    int iteration_skip_mod=0,
    int iteration_skip_phase=0,
    object stop_signal=None,
    bint concurrent_table=False,
):
    cdef Search* search
    cdef NativeTranspositionTable table
    cdef NativeStrategyCards card_table
    cdef NativeStopSignal stop_signal_owner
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
    if advance_tt_generation:
        table.advance_generation()
    search = <Search*>calloc(1, sizeof(Search))
    if search == NULL:
        raise MemoryError()
    search.tt_entries = table.entries
    search.tt_counters = table.counters
    search.tt_mask = (<uint32_t>1 << active_tt_log) - 1
    search.tt_generation = table.current_generation
    search.strategy_cards = NULL
    search.strategy_card_count = 0
    search.strategy_card_max_pieces = 0
    search.strategy_card_max_major = 0
    if strategy_cards is not None:
        if not isinstance(strategy_cards, NativeStrategyCards):
            raise TypeError(
                "strategy_cards must be NativeStrategyCards"
            )
        card_table = <NativeStrategyCards>strategy_cards
        search.strategy_cards = card_table.entries
        search.strategy_card_count = card_table.entry_count
        search.strategy_card_max_pieces = card_table.piece_limit
        search.strategy_card_max_major = card_table.major_limit
    search.tt_concurrent = concurrent_table
    search.natural_limit_enabled = 1 if natural_limit_enabled else 0
    search.strict_check_repetitions = (
        1 if strict_check_repetitions else 0
    )
    search.stop_signal = NULL
    if stop_signal is not None:
        if not isinstance(stop_signal, NativeStopSignal):
            raise TypeError("stop_signal must be NativeStopSignal")
        stop_signal_owner = <NativeStopSignal>stop_signal
        search.stop_signal = &stop_signal_owner.value

    try:
        initialize_board(&search.board, position)
        search.strategy_cards_enabled = (
            search.strategy_card_count > 0
            and search.board.phase_pieces
            <= search.strategy_card_max_major + max_depth
        )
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
                depth < max_depth
                and iteration_skip_mod > 0
                and (depth + iteration_skip_phase) % iteration_skip_mod == 0
            ):
                continue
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
        return result
    finally:
        if search.tt_counters != NULL:
            cc_tt_add_u64(
                &search.tt_counters[0],
                <uint64_t>search.tt_write_attempts,
            )
            cc_tt_add_u64(
                &search.tt_counters[1],
                <uint64_t>search.tt_write_skips,
            )
            cc_tt_add_u64(
                &search.tt_counters[2],
                <uint64_t>search.tt_read_races,
            )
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
