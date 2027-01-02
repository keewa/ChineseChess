cdef inline bint board_piece_key_equal(
    Board* board,
    uint64_t key_hash,
    int key_side,
    uint64_t* key_pieces,
) noexcept nogil:
    cdef int index
    if board.hash != key_hash or board.side != key_side:
        return False
    for index in range(PIECE_TYPE_COUNT):
        if (
            board.pieces[index][0] != key_pieces[index * 2]
            or board.pieces[index][1] != key_pieces[index * 2 + 1]
        ):
            return False
    return True


cdef inline bint entry_key_equals(
    RuleState* rule,
    int entry,
    uint64_t key_hash,
    int key_side,
    uint64_t* key_pieces,
) noexcept nogil:
    cdef int index
    cdef int offset = entry * PIECE_TYPE_COUNT * 2
    if rule.entry_hash[entry] != key_hash or rule.entry_side[entry] != key_side:
        return False
    for index in range(PIECE_TYPE_COUNT):
        if (
            rule.entry_pieces[offset + index * 2] != key_pieces[index * 2]
            or rule.entry_pieces[offset + index * 2 + 1] != key_pieces[index * 2 + 1]
        ):
            return False
    return True


cdef inline bint root_key_equals(
    RuleState* rule,
    uint64_t key_hash,
    int key_side,
    uint64_t* key_pieces,
) noexcept nogil:
    cdef int index
    if rule.root_hash != key_hash or rule.root_side != key_side:
        return False
    for index in range(PIECE_TYPE_COUNT):
        if (
            rule.root_pieces[index][0] != key_pieces[index * 2]
            or rule.root_pieces[index][1] != key_pieces[index * 2 + 1]
        ):
            return False
    return True


cdef inline bint entry_key_matches_board(RuleState* rule, int entry, Board* board) noexcept nogil:
    cdef int index
    cdef int offset = entry * PIECE_TYPE_COUNT * 2
    if rule.entry_hash[entry] != board.hash or rule.entry_side[entry] != board.side:
        return False
    for index in range(PIECE_TYPE_COUNT):
        if (
            rule.entry_pieces[offset + index * 2] != board.pieces[index][0]
            or rule.entry_pieces[offset + index * 2 + 1] != board.pieces[index][1]
        ):
            return False
    return True


cdef void occ_clear(Search* search) noexcept nogil:
    cdef int index
    for index in range(OCC_SIZE):
        search.rule.occ_state[index] = OCC_EMPTY
        search.rule.occ_count[index] = 0
    search.rule.occ_deleted = 0


cdef void occ_insert_key(
    Search* search,
    uint64_t key_hash,
    int key_side,
    uint64_t* key_pieces,
) noexcept nogil:
    cdef int slot = <int>(key_hash & OCC_MASK)
    cdef int first_deleted = -1
    cdef int probe
    cdef int index
    cdef int offset
    cdef int same
    for probe in range(OCC_SIZE):
        if search.rule.occ_state[slot] == OCC_EMPTY:
            break
        if search.rule.occ_state[slot] == OCC_DELETED:
            if first_deleted < 0:
                first_deleted = slot
        elif (
            search.rule.occ_hash[slot] == key_hash
            and search.rule.occ_side[slot] == key_side
        ):
            offset = slot * PIECE_TYPE_COUNT * 2
            same = 1
            for index in range(PIECE_TYPE_COUNT * 2):
                if search.rule.occ_pieces[offset + index] != key_pieces[index]:
                    same = 0
                    break
            if same:
                search.rule.occ_count[slot] += 1
                return
        slot = (slot + 1) & OCC_MASK

    if first_deleted >= 0:
        slot = first_deleted
        search.rule.occ_deleted -= 1
    search.rule.occ_state[slot] = OCC_ACTIVE
    search.rule.occ_hash[slot] = key_hash
    search.rule.occ_side[slot] = key_side
    search.rule.occ_count[slot] = 1
    offset = slot * PIECE_TYPE_COUNT * 2
    for index in range(PIECE_TYPE_COUNT * 2):
        search.rule.occ_pieces[offset + index] = key_pieces[index]


cdef int occ_find_key(
    Search* search,
    uint64_t key_hash,
    int key_side,
    uint64_t* key_pieces,
) noexcept nogil:
    cdef int slot = <int>(key_hash & OCC_MASK)
    cdef int probe
    cdef int index
    cdef int offset
    for probe in range(OCC_SIZE):
        if search.rule.occ_state[slot] == OCC_EMPTY:
            return -1
        if (
            search.rule.occ_state[slot] == OCC_ACTIVE
            and search.rule.occ_hash[slot] == key_hash
            and search.rule.occ_side[slot] == key_side
        ):
            offset = slot * PIECE_TYPE_COUNT * 2
            index = 0
            while index < PIECE_TYPE_COUNT * 2 and search.rule.occ_pieces[offset + index] == key_pieces[index]:
                index += 1
            if index == PIECE_TYPE_COUNT * 2:
                return slot
        slot = (slot + 1) & OCC_MASK
    return -1


cdef void occ_rebuild(Search* search) noexcept nogil:
    cdef int entry
    cdef int first_entry = search.rule.active_start
    occ_clear(search)
    if search.rule.active_start == 0:
        occ_insert_key(
            search,
            search.rule.root_hash,
            search.rule.root_side,
            &search.rule.root_pieces[0][0],
        )
    if first_entry < 0:
        first_entry = 0
    for entry in range(first_entry, search.rule.entry_count):
        occ_insert_key(
            search,
            search.rule.entry_hash[entry],
            search.rule.entry_side[entry],
            &search.rule.entry_pieces[entry * PIECE_TYPE_COUNT * 2],
        )


cdef int occurrence_count_current(Search* search) noexcept nogil:
    cdef int slot = occ_find_key(
        search,
        search.board.hash,
        search.board.side,
        &search.board.pieces[0][0],
    )
    if slot < 0:
        return 0
    return search.rule.occ_count[slot]


cdef void history_record_move(
    Search* search,
    int32_t move,
    int mover,
    int captured,
    int gave_check,
) noexcept nogil:
    cdef int entry = search.rule.entry_count
    cdef int index
    cdef int offset
    if entry >= MAX_HISTORY:
        search.overflow = 1
        return
    offset = entry * PIECE_TYPE_COUNT * 2
    search.rule.capture_age_before[entry] = search.rule.capture_age
    search.rule.restore_active_start[entry] = -1
    search.rule.entry_move[entry] = move
    search.rule.entry_mover[entry] = mover
    search.rule.entry_gave_check[entry] = gave_check
    search.rule.entry_hash[entry] = search.board.hash
    search.rule.entry_side[entry] = search.board.side
    for index in range(PIECE_TYPE_COUNT):
        search.rule.entry_pieces[offset + index * 2] = search.board.pieces[index][0]
        search.rule.entry_pieces[offset + index * 2 + 1] = search.board.pieces[index][1]
    search.rule.entry_count += 1
    if captured >= 0:
        search.rule.capture_age = 0
    else:
        search.rule.capture_age += 1
    occ_insert_key(
        search,
        search.board.hash,
        search.board.side,
        &search.board.pieces[0][0],
    )


cdef void history_record_null(Search* search, int mover) noexcept nogil:
    cdef int entry = search.rule.entry_count
    cdef int index
    cdef int offset
    if entry >= MAX_HISTORY:
        search.overflow = 1
        return
    offset = entry * PIECE_TYPE_COUNT * 2
    search.rule.capture_age_before[entry] = search.rule.capture_age
    search.rule.restore_active_start[entry] = search.rule.active_start
    search.rule.entry_move[entry] = NO_MOVE
    search.rule.entry_mover[entry] = mover
    search.rule.entry_gave_check[entry] = 0
    search.rule.entry_hash[entry] = search.board.hash
    search.rule.entry_side[entry] = search.board.side
    for index in range(PIECE_TYPE_COUNT):
        search.rule.entry_pieces[offset + index * 2] = search.board.pieces[index][0]
        search.rule.entry_pieces[offset + index * 2 + 1] = search.board.pieces[index][1]
    search.rule.active_start = entry + 1
    search.rule.entry_count += 1
    occ_rebuild(search)


cdef void history_pop(Search* search) noexcept nogil:
    cdef int entry = search.rule.entry_count - 1
    cdef int slot
    cdef int offset = entry * PIECE_TYPE_COUNT * 2
    if entry < 0:
        search.overflow = 1
        return
    if search.rule.entry_move[entry] == NO_MOVE:
        search.rule.entry_count -= 1
        search.rule.active_start = search.rule.restore_active_start[entry]
        search.rule.capture_age = search.rule.capture_age_before[entry]
        occ_rebuild(search)
        return
    slot = occ_find_key(
        search,
        search.rule.entry_hash[entry],
        search.rule.entry_side[entry],
        &search.rule.entry_pieces[offset],
    )
    search.rule.entry_count -= 1
    search.rule.capture_age = search.rule.capture_age_before[entry]
    if slot >= 0:
        if search.rule.occ_count[slot] > 1:
            search.rule.occ_count[slot] -= 1
        else:
            search.rule.occ_state[slot] = OCC_DELETED
            search.rule.occ_count[slot] = 0
            search.rule.occ_deleted += 1
    if search.rule.occ_deleted > 256:
        occ_rebuild(search)


cdef inline bint rule_critical(Search* search) noexcept nogil:
    return (
        search.natural_limit_enabled
        and search.rule.capture_age >= RULE_CRITICAL_PLIES
    )


cdef void load_rule_position(
    RuleState* rule,
    int ply,
    Board* board,
) noexcept nogil:
    cdef int piece
    cdef int square_index
    cdef int word
    cdef int offset
    cdef uint64_t mask
    memset(board, 0, sizeof(Board))
    if ply == 0:
        for piece in range(PIECE_TYPE_COUNT):
            board.pieces[piece][0] = rule.root_pieces[piece][0]
            board.pieces[piece][1] = rule.root_pieces[piece][1]
        board.side = rule.root_side
    else:
        offset = (ply - 1) * PIECE_TYPE_COUNT * 2
        for piece in range(PIECE_TYPE_COUNT):
            board.pieces[piece][0] = rule.entry_pieces[offset + piece * 2]
            board.pieces[piece][1] = rule.entry_pieces[offset + piece * 2 + 1]
        board.side = rule.entry_side[ply - 1]
    for piece in range(PIECE_TYPE_COUNT):
        board.color_mask[piece // PIECES_PER_SIDE][0] |= board.pieces[piece][0]
        board.color_mask[piece // PIECES_PER_SIDE][1] |= board.pieces[piece][1]
    for square_index in range(SQUARE_COUNT):
        board.square_piece[square_index] = -1
    for piece in range(PIECE_TYPE_COUNT):
        for word in range(2):
            mask = board.pieces[piece][word]
            while mask:
                square_index = cc_ctz64(mask) + word * 64
                if square_index < SQUARE_COUNT:
                    board.square_piece[square_index] = piece
                mask &= mask - 1


cdef bint moved_piece_attacks(
    Board* board,
    int piece,
    int source,
    int target,
) noexcept nogil:
    cdef int piece_color = piece // PIECES_PER_SIDE
    cdef int piece_type = piece % PIECES_PER_SIDE
    cdef int source_row = source // BOARD_WIDTH
    cdef int source_col = source % BOARD_WIDTH
    cdef int target_row = target // BOARD_WIDTH
    cdef int target_col = target % BOARD_WIDTH
    cdef int row_delta = target_row - source_row
    cdef int col_delta = target_col - source_col
    cdef int target_word = target >> 6
    cdef uint64_t target_bit = <uint64_t>1 << (target & 63)
    cdef int count
    cdef int entry
    cdef int leg_row
    cdef int leg_col
    cdef int direction
    cdef int index
    cdef int square_index
    cdef int blockers = 0
    if piece_type == KING:
        return (
            KING_TARGETS[piece_color][source][target_word] & target_bit
        ) != 0
    if piece_type == ADVISOR:
        return (
            ADVISOR_TARGETS[piece_color][source][target_word] & target_bit
        ) != 0
    if piece_type == PAWN:
        return (
            PAWN_TARGETS[piece_color][source][target_word] & target_bit
        ) != 0
    if piece_type == ELEPHANT:
        count = ELEPHANT_COUNT[piece_color][source]
        for entry in range(count):
            if ELEPHANT_TARGET[piece_color][source][entry] == target:
                return (
                    board.square_piece[
                        ELEPHANT_BLOCKER[piece_color][source][entry]
                    ]
                    < 0
                )
        return False
    if piece_type == HORSE:
        if not (
            (abs(row_delta) == 2 and abs(col_delta) == 1)
            or (abs(row_delta) == 1 and abs(col_delta) == 2)
        ):
            return False
        if abs(row_delta) == 2:
            leg_row = source_row + (1 if row_delta > 0 else -1)
            leg_col = source_col
        else:
            leg_row = source_row
            leg_col = source_col + (1 if col_delta > 0 else -1)
        return board.square_piece[leg_row * BOARD_WIDTH + leg_col] < 0
    if piece_type != ROOK and piece_type != CANNON:
        return False
    for direction in range(4):
        blockers = 0
        for index in range(RAY_COUNT[source][direction]):
            square_index = RAY_SQUARE[source][direction][index]
            if square_index == target:
                if piece_type == ROOK:
                    return blockers == 0
                return blockers == 1
            if board.square_piece[square_index] >= 0:
                blockers += 1
                if blockers > 1:
                    break
    return False


cdef bint is_simplified_chase(
    Board* board,
    int attacker_piece,
    int attacker_square,
    int target_square,
) noexcept nogil:
    cdef int captured = board.square_piece[target_square]
    if captured < 0:
        return False
    if captured // PIECES_PER_SIDE == attacker_piece // PIECES_PER_SIDE:
        return False
    if not moved_piece_attacks(
        board,
        attacker_piece,
        attacker_square,
        target_square,
    ):
        return False
    return True


cdef int cycle_action(
    RuleState* rule,
    int previous_ply,
    int wanted_color,
) noexcept nogil:
    cdef Board board
    cdef int identities[SQUARE_COUNT]
    cdef uint8_t possible[SQUARE_COUNT]
    cdef uint8_t found[SQUARE_COUNT]
    cdef int next_identity = 0
    cdef int square_index
    cdef int entry
    cdef int move
    cdef int mover
    cdef int source
    cdef int target
    cdef int moving_identity
    cdef int identity
    cdef bint has_move = False
    cdef bint all_check = True
    cdef bint chase_possible = True
    for square_index in range(SQUARE_COUNT):
        identities[square_index] = -1
        possible[square_index] = 0
    load_rule_position(rule, previous_ply, &board)
    for square_index in range(SQUARE_COUNT):
        if board.square_piece[square_index] >= 0:
            identities[square_index] = next_identity
            if next_identity < SQUARE_COUNT:
                possible[next_identity] = 1
            next_identity += 1
    for entry in range(previous_ply, rule.entry_count):
        move = rule.entry_move[entry]
        if move == NO_MOVE:
            return 0
        source = move_from(move)
        target = move_to(move)
        mover = rule.entry_mover[entry]
        moving_identity = identities[source]
        identities[source] = -1
        identities[target] = moving_identity
        if mover != wanted_color:
            continue
        has_move = True
        if rule.entry_gave_check[entry]:
            chase_possible = False
            continue
        all_check = False
        load_rule_position(rule, entry + 1, &board)
        for square_index in range(SQUARE_COUNT):
            found[square_index] = 0
        for square_index in range(SQUARE_COUNT):
            identity = identities[square_index]
            if identity < 0:
                continue
            if is_simplified_chase(
                &board,
                move_piece(move),
                target,
                square_index,
            ):
                found[identity] = 1
        for square_index in range(next_identity):
            possible[square_index] &= found[square_index]
    if not has_move:
        return 0
    if all_check:
        return 1
    if not chase_possible:
        return 0
    for square_index in range(next_identity):
        if possible[square_index]:
            return 2
    return 0


cdef void _initialize_search_rule(Search* search, Board* board) noexcept nogil:
    cdef int index
    search.rule.root_hash = board.hash
    search.rule.root_side = board.side
    for index in range(PIECE_TYPE_COUNT):
        search.rule.root_pieces[index][0] = board.pieces[index][0]
        search.rule.root_pieces[index][1] = board.pieces[index][1]
    search.rule.entry_count = 0
    search.rule.active_start = 0
    search.rule.capture_age = 0
    occ_clear(search)


cdef void _initialize_rule_state(
    Search* search,
    Board* board,
    object rule_history,
) except *:
    cdef int index
    cdef int entry
    cdef int offset
    cdef int count
    cdef object history_entries
    cdef object item
    cdef object move

    if rule_history is None:
        _initialize_search_rule(search, board)
        return

    current_key = rule_history.current_key
    if (
        current_key.zobrist_hash != board.hash
        or current_key.side != board.side
        or not board_matches_key(board, current_key)
    ):
        raise ValueError("search position does not match rule history")

    root_key = rule_history.root_key
    search.rule.root_hash = <uint64_t>root_key.zobrist_hash
    search.rule.root_side = <int8_t>root_key.side
    for index in range(PIECE_TYPE_COUNT):
        search.rule.root_pieces[index][0] = <uint64_t>(
            root_key.pieces[index] & 0xFFFFFFFFFFFFFFFF
        )
        search.rule.root_pieces[index][1] = <uint64_t>(
            root_key.pieces[index] >> 64
        )
    search.rule.active_start = <int32_t>rule_history._active_start
    search.rule.capture_age = <int32_t>rule_history._capture_age
    history_entries = rule_history.resolved_entries()
    count = len(history_entries)
    if count > MAX_HISTORY:
        raise RuntimeError("rule history is too long for the native search backend")
    search.rule.entry_count = count
    for entry in range(count):
        item = history_entries[entry]
        offset = entry * PIECE_TYPE_COUNT * 2
        move = item.move
        if move is None:
            search.rule.entry_move[entry] = NO_MOVE
        else:
            search.rule.entry_move[entry] = encode_move(
                move.piece,
                move.from_square,
                move.to_square,
            )
        search.rule.entry_mover[entry] = <int8_t>item.mover
        search.rule.entry_gave_check[entry] = 1 if item.gave_check else 0
        search.rule.entry_hash[entry] = <uint64_t>item.key.zobrist_hash
        search.rule.entry_side[entry] = <int8_t>item.key.side
        for index in range(PIECE_TYPE_COUNT):
            search.rule.entry_pieces[offset + index * 2] = <uint64_t>(
                item.key.pieces[index] & 0xFFFFFFFFFFFFFFFF
            )
            search.rule.entry_pieces[offset + index * 2 + 1] = <uint64_t>(
                item.key.pieces[index] >> 64
            )
        search.rule.capture_age_before[entry] = <int32_t>rule_history._capture_age_before[entry]
        restore = rule_history._null_restore[entry]
        if restore is None:
            search.rule.restore_active_start[entry] = -1
        else:
            search.rule.restore_active_start[entry] = <int32_t>restore[0]
    occ_rebuild(search)


cdef bint board_matches_key(Board* board, object key) except *:
    cdef int index
    for index in range(PIECE_TYPE_COUNT):
        value = (
            (<object>board.pieces[index][1]) << 64
        ) | <object>board.pieces[index][0]
        if value != key.pieces[index]:
            return False
    return True


cdef int previous_occurrence_ply(Search* search) noexcept nogil:
    cdef int entry
    for entry in range(search.rule.entry_count - 2, search.rule.active_start - 1, -1):
        if entry_key_matches_board(&search.rule, entry, &search.board):
            return entry + 1
    if search.rule.active_start == 0 and root_key_equals(
        &search.rule,
        search.board.hash,
        search.board.side,
        &search.board.pieces[0][0],
    ):
        return 0
    return -1


cdef int32_t rule_result(Search* search, int ply) noexcept nogil:
    cdef bint repeated
    cdef bint natural_limit
    cdef bint strict_check
    cdef int previous_ply
    cdef int red_action
    cdef int black_action
    cdef int loser = -1
    cdef int occurrences
    if ply == 0:
        search.path_repeated = 0
        return INFINITY + 1
    occurrences = occurrence_count_current(search)
    search.path_repeated = 1 if occurrences >= 2 else 0
    repeated = occurrences >= SEARCH_REPETITION_LIMIT
    natural_limit = (
        search.natural_limit_enabled
        and search.rule.capture_age >= NATURAL_LIMIT_PLIES
    )
    strict_check = (
        search.strict_check_repetitions
        and occurrences >= 2
    )
    if not repeated and not natural_limit and not strict_check:
        return INFINITY + 1
    if not has_any_legal_move(search):
        return -MATE_SCORE + ply
    if repeated:
        previous_ply = previous_occurrence_ply(search)
        if previous_ply < 0:
            return 0
        red_action = cycle_action(
            &search.rule,
            previous_ply,
            RED,
        )
        black_action = cycle_action(
            &search.rule,
            previous_ply,
            BLACK,
        )
        if red_action and black_action:
            return 0
        if red_action:
            loser = RED
        elif black_action:
            loser = BLACK
        if loser < 0:
            return 0
        if loser == search.board.side:
            return -MATE_SCORE + ply
        return MATE_SCORE - ply
    if strict_check:
        previous_ply = previous_occurrence_ply(search)
        if previous_ply >= 0:
            red_action = cycle_action(
                &search.rule,
                previous_ply,
                RED,
            )
            black_action = cycle_action(
                &search.rule,
                previous_ply,
                BLACK,
            )
            if red_action == 1 and black_action == 0:
                loser = RED
            elif black_action == 1 and red_action == 0:
                loser = BLACK
            else:
                loser = -1
            if loser >= 0:
                if loser == search.board.side:
                    return -MATE_SCORE + ply
                return MATE_SCORE - ply
    if natural_limit:
        return 0
    return INFINITY + 1
