cdef void initialize_board(Board* board, object position):
    cdef int piece
    cdef int word
    cdef int square_index
    cdef uint64_t mask
    cdef object piece_value
    cdef int32_t eval_linear = 0
    cdef int32_t phase_pieces = 0
    cdef int32_t cannon_balance = 0
    cdef int32_t major_score = 0
    cdef int32_t pawn_delta = 0
    cdef int color
    for color in range(2):
        board.pawn_count[color] = 0
        board.advisor_count[color] = 0
        board.elephant_count[color] = 0
    for piece in range(PIECE_TYPE_COUNT):
        piece_value = position.pieces[piece]
        board.pieces[piece][0] = <uint64_t>(piece_value & 0xFFFFFFFFFFFFFFFF)
        board.pieces[piece][1] = <uint64_t>(piece_value >> 64)
    for word in range(2):
        board.color_mask[RED][word] = 0
        board.color_mask[BLACK][word] = 0
    for square_index in range(SQUARE_COUNT):
        board.square_piece[square_index] = -1
    for piece in range(PIECE_TYPE_COUNT):
        for word in range(2):
            mask = board.pieces[piece][word]
            board.color_mask[piece // PIECES_PER_SIDE][word] |= mask
            while mask:
                square_index = cc_ctz64(mask) + word * 64
                if square_index < SQUARE_COUNT:
                    board.square_piece[square_index] = piece
                    eval_linear += PIECE_SQUARE[square_index][piece]
                    if (
                        piece % PIECES_PER_SIDE == ROOK
                        or piece % PIECES_PER_SIDE == HORSE
                        or piece % PIECES_PER_SIDE == CANNON
                    ):
                        phase_pieces += 1
                        major_score += MAJOR_PHASE_VALUE[piece % PIECES_PER_SIDE]
                    if piece % PIECES_PER_SIDE == PAWN:
                        pawn_delta += PAWN_PHASE_DELTA[square_index][piece]
                        board.pawn_count[piece // PIECES_PER_SIDE] += 1
                    elif piece % PIECES_PER_SIDE == ADVISOR:
                        board.advisor_count[piece // PIECES_PER_SIDE] += 1
                    elif piece % PIECES_PER_SIDE == ELEPHANT:
                        board.elephant_count[piece // PIECES_PER_SIDE] += 1
                    if piece == CANNON:
                        cannon_balance += 1
                    elif piece == PIECES_PER_SIDE + CANNON:
                        cannon_balance -= 1
                mask &= mask - 1
    board.eval_linear = eval_linear
    board.phase_pieces = phase_pieces
    board.cannon_balance = cannon_balance
    board.major_score = major_score
    board.pawn_delta = pawn_delta
    board.side = <int8_t>position.side
    board.halfmove_clock = <int32_t>position.halfmove_clock
    board.fullmove_number = <int32_t>position.fullmove_number
    board.hash = <uint64_t>position.zobrist_hash
cdef inline int ray_nearest_square(
    uint64_t low,
    uint64_t high,
    bint high_first,
) noexcept nogil:
    if high_first:
        if high:
            return 64 + cc_msb64(high)
        if low:
            return cc_msb64(low)
        return -1
    if low:
        return cc_ctz64(low)
    if high:
        return 64 + cc_ctz64(high)
    return -1


cdef inline int is_attacked(Board* board, int target, int by_color) noexcept nogil:
    cdef int base = by_color * PIECES_PER_SIDE
    cdef int index
    cdef int source
    cdef int blocker
    cdef int direction
    cdef int first
    cdef int second
    cdef uint64_t occupancy_low
    cdef uint64_t occupancy_high
    cdef uint64_t ray_low
    cdef uint64_t ray_high
    if (
        PAWN_ATTACKERS[by_color][target][0] & board.pieces[base + PAWN][0]
        or PAWN_ATTACKERS[by_color][target][1] & board.pieces[base + PAWN][1]
    ):
        return 1
    if (
        KING_ATTACKERS[by_color][target][0] & board.pieces[base + KING][0]
        or KING_ATTACKERS[by_color][target][1] & board.pieces[base + KING][1]
    ):
        return 1
    if (
        ADVISOR_ATTACKERS[by_color][target][0] & board.pieces[base + ADVISOR][0]
        or ADVISOR_ATTACKERS[by_color][target][1] & board.pieces[base + ADVISOR][1]
    ):
        return 1
    if (
        ELEPHANT_ATTACKER_MASK[by_color][target][0]
        & board.pieces[base + ELEPHANT][0]
        or ELEPHANT_ATTACKER_MASK[by_color][target][1]
        & board.pieces[base + ELEPHANT][1]
    ):
        for index in range(ELEPHANT_ATTACKER_COUNT[by_color][target]):
            source = ELEPHANT_ATTACKER_SOURCE[by_color][target][index]
            blocker = ELEPHANT_ATTACKER_BLOCKER[by_color][target][index]
            if (
                board.square_piece[source] == base + ELEPHANT
                and board.square_piece[blocker] < 0
            ):
                return 1
    if (
        HORSE_ATTACKER_MASK[by_color][target][0]
        & board.pieces[base + HORSE][0]
        or HORSE_ATTACKER_MASK[by_color][target][1]
        & board.pieces[base + HORSE][1]
    ):
        for index in range(HORSE_ATTACKER_COUNT[by_color][target]):
            source = HORSE_ATTACKER_SOURCE[by_color][target][index]
            blocker = HORSE_ATTACKER_BLOCKER[by_color][target][index]
            if (
                board.square_piece[source] == base + HORSE
                and board.square_piece[blocker] < 0
            ):
                return 1
    occupancy_low = (
        board.color_mask[RED][0] | board.color_mask[BLACK][0]
    )
    occupancy_high = (
        board.color_mask[RED][1] | board.color_mask[BLACK][1]
    )
    for direction in range(4):
        ray_low = occupancy_low & RAY_MASK[target][direction][0]
        ray_high = occupancy_high & RAY_MASK[target][direction][1]
        first = ray_nearest_square(
            ray_low,
            ray_high,
            direction == 0 or direction == 2,
        )
        if first < 0:
            continue
        if board.square_piece[first] == base + ROOK:
            return 1
        if first < 64:
            ray_low &= ~(<uint64_t>1 << first)
        else:
            ray_high &= ~(<uint64_t>1 << (first - 64))
        second = ray_nearest_square(
            ray_low,
            ray_high,
            direction == 0 or direction == 2,
        )
        if second >= 0 and board.square_piece[second] == base + CANNON:
            return 1
    return 0


cdef inline int king_square(Board* board, int color) noexcept nogil:
    cdef uint64_t high = board.pieces[color * PIECES_PER_SIDE + KING][1]
    if high:
        return 64 + cc_msb64(high)
    return cc_msb64(board.pieces[color * PIECES_PER_SIDE + KING][0])


cdef inline int is_in_check(Board* board, int color) noexcept nogil:
    cdef int king = king_square(board, color)
    cdef int enemy_king = king_square(board, color ^ 1)
    cdef int king_row = king // BOARD_WIDTH
    cdef int king_col = king % BOARD_WIDTH
    cdef int enemy_row = enemy_king // BOARD_WIDTH
    cdef int enemy_col = enemy_king % BOARD_WIDTH
    cdef int direction
    cdef uint64_t occupancy_low
    cdef uint64_t occupancy_high
    if is_attacked(board, king, color ^ 1):
        return 1
    if king_col != enemy_col:
        return 0
    direction = 1 if enemy_row > king_row else 0
    occupancy_low = (
        board.color_mask[RED][0] | board.color_mask[BLACK][0]
    )
    occupancy_high = (
        board.color_mask[RED][1] | board.color_mask[BLACK][1]
    )
    return (
        1
        if ray_nearest_square(
            occupancy_low & RAY_MASK[king][direction][0],
            occupancy_high & RAY_MASK[king][direction][1],
            direction == 0,
        )
        == enemy_king
        else 0
    )


cdef inline void append_move(
    Search* search,
    int32_t* moves,
    int* count,
    int piece,
    int from_square,
    int to_square,
) noexcept nogil:
    if count[0] >= MAX_MOVES:
        search.overflow = 1
        return
    moves[count[0]] = encode_move(piece, from_square, to_square)
    count[0] += 1


cdef inline void append_move_bits(
    Search* search,
    int32_t* moves,
    int* count,
    int piece,
    int source,
    uint64_t low,
    uint64_t high,
    bint high_first,
) noexcept nogil:
    cdef int target
    if high_first:
        while high:
            target = 64 + cc_msb64(high)
            high ^= <uint64_t>1 << (target - 64)
            append_move(search, moves, count, piece, source, target)
        while low:
            target = cc_msb64(low)
            low ^= <uint64_t>1 << target
            append_move(search, moves, count, piece, source, target)
    else:
        while low:
            target = cc_ctz64(low)
            low &= low - 1
            append_move(search, moves, count, piece, source, target)
        while high:
            target = 64 + cc_ctz64(high)
            high &= high - 1
            append_move(search, moves, count, piece, source, target)


cdef int generate_moves(
    Search* search,
    int32_t* moves,
    bint captures_only,
) noexcept nogil:
    cdef Board* board = &search.board
    cdef int side = board.side
    cdef int base = side * PIECES_PER_SIDE
    cdef uint64_t mask
    cdef uint64_t targets
    cdef uint64_t targets_low
    cdef uint64_t targets_high
    cdef uint64_t occupancy_low
    cdef uint64_t occupancy_high
    cdef uint64_t ray_low
    cdef uint64_t ray_high
    cdef int source
    cdef int target
    cdef int word
    cdef int target_word
    cdef int index
    cdef int direction
    cdef int first
    cdef int second
    cdef int distance
    cdef int count = 0
    cdef int occupied_piece
    occupancy_low = board.color_mask[RED][0] | board.color_mask[BLACK][0]
    occupancy_high = board.color_mask[RED][1] | board.color_mask[BLACK][1]

    for word in range(2):
        mask = board.pieces[base + KING][word]
        while mask:
            source = cc_ctz64(mask) + word * 64
            mask &= mask - 1
            for target_word in range(2):
                if captures_only:
                    targets = KING_TARGETS[side][source][target_word] & board.color_mask[side ^ 1][target_word]
                else:
                    targets = KING_TARGETS[side][source][target_word] & ~board.color_mask[side][target_word]
                while targets:
                    target = cc_ctz64(targets) + target_word * 64
                    targets &= targets - 1
                    append_move(search, moves, &count, base + KING, source, target)

    for word in range(2):
        mask = board.pieces[base + ADVISOR][word]
        while mask:
            source = cc_ctz64(mask) + word * 64
            mask &= mask - 1
            for target_word in range(2):
                if captures_only:
                    targets = ADVISOR_TARGETS[side][source][target_word] & board.color_mask[side ^ 1][target_word]
                else:
                    targets = ADVISOR_TARGETS[side][source][target_word] & ~board.color_mask[side][target_word]
                while targets:
                    target = cc_ctz64(targets) + target_word * 64
                    targets &= targets - 1
                    append_move(search, moves, &count, base + ADVISOR, source, target)

    for word in range(2):
        mask = board.pieces[base + ELEPHANT][word]
        while mask:
            source = cc_ctz64(mask) + word * 64
            mask &= mask - 1
            for index in range(ELEPHANT_COUNT[side][source]):
                target = ELEPHANT_TARGET[side][source][index]
                occupied_piece = board.square_piece[target]
                if captures_only:
                    if occupied_piece < 0 or occupied_piece // PIECES_PER_SIDE == side:
                        continue
                elif occupied_piece >= 0 and occupied_piece // PIECES_PER_SIDE == side:
                    continue
                if board.square_piece[ELEPHANT_BLOCKER[side][source][index]] < 0:
                    append_move(search, moves, &count, base + ELEPHANT, source, target)

    for word in range(2):
        mask = board.pieces[base + HORSE][word]
        while mask:
            source = cc_ctz64(mask) + word * 64
            mask &= mask - 1
            for index in range(HORSE_COUNT[side][source]):
                target = HORSE_TARGET[side][source][index]
                occupied_piece = board.square_piece[target]
                if captures_only:
                    if occupied_piece < 0 or occupied_piece // PIECES_PER_SIDE == side:
                        continue
                elif occupied_piece >= 0 and occupied_piece // PIECES_PER_SIDE == side:
                    continue
                if board.square_piece[HORSE_BLOCKER[side][source][index]] < 0:
                    append_move(search, moves, &count, base + HORSE, source, target)

    for word in range(2):
        mask = board.pieces[base + PAWN][word]
        while mask:
            source = cc_ctz64(mask) + word * 64
            mask &= mask - 1
            for target_word in range(2):
                if captures_only:
                    targets = PAWN_TARGETS[side][source][target_word] & board.color_mask[side ^ 1][target_word]
                else:
                    targets = PAWN_TARGETS[side][source][target_word] & ~board.color_mask[side][target_word]
                while targets:
                    target = cc_ctz64(targets) + target_word * 64
                    targets &= targets - 1
                    append_move(search, moves, &count, base + PAWN, source, target)

    for word in range(2):
        mask = board.pieces[base + ROOK][word]
        while mask:
            source = cc_ctz64(mask) + word * 64
            mask &= mask - 1
            for direction in range(4):
                ray_low = occupancy_low & RAY_MASK[source][direction][0]
                ray_high = occupancy_high & RAY_MASK[source][direction][1]
                first = ray_nearest_square(
                    ray_low,
                    ray_high,
                    direction == 0 or direction == 2,
                )
                if captures_only:
                    if (
                        first < 0
                        or board.square_piece[first] // PIECES_PER_SIDE == side
                    ):
                        continue
                    if first < 64:
                        targets_low = <uint64_t>1 << first
                        targets_high = 0
                    else:
                        targets_low = 0
                        targets_high = <uint64_t>1 << (first - 64)
                else:
                    if first < 0:
                        distance = RAY_COUNT[source][direction]
                    else:
                        distance = RAY_SQUARE_INDEX[source][direction][first]
                    targets_low = RAY_PREFIX_MASK[source][direction][distance][0]
                    targets_high = RAY_PREFIX_MASK[source][direction][distance][1]
                    if (
                        first >= 0
                        and board.square_piece[first] // PIECES_PER_SIDE == side
                    ):
                        if first < 64:
                            targets_low &= ~(<uint64_t>1 << first)
                        else:
                            targets_high &= ~(<uint64_t>1 << (first - 64))
                append_move_bits(
                    search,
                    moves,
                    &count,
                    base + ROOK,
                    source,
                    targets_low,
                    targets_high,
                    direction == 0 or direction == 2,
                )

    for word in range(2):
        mask = board.pieces[base + CANNON][word]
        while mask:
            source = cc_ctz64(mask) + word * 64
            mask &= mask - 1
            for direction in range(4):
                ray_low = occupancy_low & RAY_MASK[source][direction][0]
                ray_high = occupancy_high & RAY_MASK[source][direction][1]
                first = ray_nearest_square(
                    ray_low,
                    ray_high,
                    direction == 0 or direction == 2,
                )
                if not captures_only:
                    if first < 0:
                        distance = RAY_COUNT[source][direction]
                    else:
                        distance = (
                            RAY_SQUARE_INDEX[source][direction][first] - 1
                        )
                    append_move_bits(
                        search,
                        moves,
                        &count,
                        base + CANNON,
                        source,
                        RAY_PREFIX_MASK[source][direction][distance][0],
                        RAY_PREFIX_MASK[source][direction][distance][1],
                        direction == 0 or direction == 2,
                    )
                if first < 0:
                    continue
                if first < 64:
                    ray_low &= ~(<uint64_t>1 << first)
                else:
                    ray_high &= ~(<uint64_t>1 << (first - 64))
                second = ray_nearest_square(
                    ray_low,
                    ray_high,
                    direction == 0 or direction == 2,
                )
                if (
                    second >= 0
                    and board.square_piece[second] // PIECES_PER_SIDE != side
                ):
                    append_move(
                        search,
                        moves,
                        &count,
                        base + CANNON,
                        source,
                        second,
                    )

    return count
cdef inline void make_move(Board* board, int32_t move, Undo* undo) noexcept nogil:
    cdef int piece = move_piece(move)
    cdef int from_square = move_from(move)
    cdef int to_square = move_to(move)
    cdef int from_word = from_square >> 6
    cdef int to_word = to_square >> 6
    cdef uint64_t from_bit = <uint64_t>1 << (from_square & 63)
    cdef uint64_t to_bit = <uint64_t>1 << (to_square & 63)
    cdef int8_t captured = board.square_piece[to_square]
    cdef int moving_color = board.side
    cdef int perspective
    cdef int new_local_col
    cdef int new_mirror
    cdef uint8_t orientation_changed = 0
    cdef uint8_t flip = 0
    undo.move = move
    undo.captured = captured
    undo.side = board.side
    undo.halfmove_clock = board.halfmove_clock
    undo.fullmove_number = board.fullmove_number
    undo.hash = board.hash
    if (
        board.nnue != NULL
        and piece % PIECES_PER_SIDE == KING
    ):
        perspective = piece // PIECES_PER_SIDE
        new_local_col = to_square % BOARD_WIDTH
        if perspective == BLACK:
            new_local_col = BOARD_WIDTH - 1 - new_local_col
        new_mirror = 1 if new_local_col == 5 else 0
        if new_mirror != board.nnue.mirrored[perspective]:
            orientation_changed = 1
            flip = 1
    undo.nnue_flip = flip

    if board.nnue != NULL and not flip:
        if captured >= 0:
            nnue_add_piece(board.nnue, captured, to_square, -1.0)
        nnue_add_piece(board.nnue, piece, from_square, -1.0)
        nnue_add_piece(board.nnue, piece, to_square, 1.0)
    if captured >= 0:
        board.pieces[captured][to_word] &= ~to_bit
        board.color_mask[moving_color ^ 1][to_word] &= ~to_bit
    board.pieces[piece][from_word] &= ~from_bit
    board.pieces[piece][to_word] |= to_bit
    board.square_piece[from_square] = -1
    board.square_piece[to_square] = piece
    board.color_mask[moving_color][from_word] &= ~from_bit
    board.color_mask[moving_color][to_word] |= to_bit
    board.hash ^= (
        ZOBRIST_PIECE[piece][from_square]
        ^ ZOBRIST_PIECE[piece][to_square]
        ^ ZOBRIST_SIDE
    )
    if captured >= 0:
        board.hash ^= ZOBRIST_PIECE[captured][to_square]
    if captured >= 0 or piece % PIECES_PER_SIDE == PAWN:
        board.halfmove_clock = 0
    else:
        board.halfmove_clock += 1
    if board.side == BLACK:
        board.fullmove_number += 1
    board.side ^= 1
    if board.nnue == NULL:
        board.eval_linear += (
            PIECE_SQUARE[to_square][piece]
            - PIECE_SQUARE[from_square][piece]
        )
        if piece % PIECES_PER_SIDE == PAWN:
            board.pawn_delta += (
                PAWN_PHASE_DELTA[to_square][piece]
                - PAWN_PHASE_DELTA[from_square][piece]
            )
        if captured >= 0:
            board.eval_linear -= PIECE_SQUARE[to_square][captured]
            if (
                captured % PIECES_PER_SIDE == ROOK
                or captured % PIECES_PER_SIDE == HORSE
                or captured % PIECES_PER_SIDE == CANNON
            ):
                board.phase_pieces -= 1
                board.major_score -= MAJOR_PHASE_VALUE[captured % PIECES_PER_SIDE]
            if captured % PIECES_PER_SIDE == PAWN:
                board.pawn_delta -= PAWN_PHASE_DELTA[to_square][captured]
                board.pawn_count[moving_color ^ 1] -= 1
            elif captured % PIECES_PER_SIDE == ADVISOR:
                board.advisor_count[moving_color ^ 1] -= 1
            elif captured % PIECES_PER_SIDE == ELEPHANT:
                board.elephant_count[moving_color ^ 1] -= 1
            if captured == CANNON:
                board.cannon_balance -= 1
            elif captured == PIECES_PER_SIDE + CANNON:
                board.cannon_balance += 1
    if board.nnue != NULL and flip:
        nnue_refresh(board.nnue, board)
        if orientation_changed:
            board.nnue.flips += 1
        board.nnue.refreshes += 1


cdef inline void unmake_move(Board* board, Undo* undo) noexcept nogil:
    cdef int piece = move_piece(undo.move)
    cdef int from_square = move_from(undo.move)
    cdef int to_square = move_to(undo.move)
    cdef int captured = undo.captured
    cdef int moving_color = undo.side
    cdef int from_word = from_square >> 6
    cdef int to_word = to_square >> 6
    cdef uint64_t from_bit = <uint64_t>1 << (from_square & 63)
    cdef uint64_t to_bit = <uint64_t>1 << (to_square & 63)
    if board.nnue != NULL and not undo.nnue_flip:
        nnue_add_piece(board.nnue, piece, to_square, -1.0)
        nnue_add_piece(board.nnue, piece, from_square, 1.0)
        if captured >= 0:
            nnue_add_piece(board.nnue, captured, to_square, 1.0)
    board.pieces[piece][to_word] &= ~to_bit
    board.pieces[piece][from_word] |= from_bit
    board.square_piece[from_square] = piece
    board.square_piece[to_square] = captured
    board.color_mask[moving_color][to_word] &= ~to_bit
    board.color_mask[moving_color][from_word] |= from_bit
    if captured >= 0:
        board.pieces[captured][to_word] |= to_bit
        board.color_mask[moving_color ^ 1][to_word] |= to_bit
    board.side = undo.side
    board.halfmove_clock = undo.halfmove_clock
    board.fullmove_number = undo.fullmove_number
    board.hash = undo.hash
    if board.nnue == NULL:
        board.eval_linear -= (
            PIECE_SQUARE[to_square][piece]
            - PIECE_SQUARE[from_square][piece]
        )
        if piece % PIECES_PER_SIDE == PAWN:
            board.pawn_delta -= (
                PAWN_PHASE_DELTA[to_square][piece]
                - PAWN_PHASE_DELTA[from_square][piece]
            )
        if captured >= 0:
            board.eval_linear += PIECE_SQUARE[to_square][captured]
            if (
                captured % PIECES_PER_SIDE == ROOK
                or captured % PIECES_PER_SIDE == HORSE
                or captured % PIECES_PER_SIDE == CANNON
            ):
                board.phase_pieces += 1
                board.major_score += MAJOR_PHASE_VALUE[captured % PIECES_PER_SIDE]
            if captured % PIECES_PER_SIDE == PAWN:
                board.pawn_delta += PAWN_PHASE_DELTA[to_square][captured]
                board.pawn_count[moving_color ^ 1] += 1
            elif captured % PIECES_PER_SIDE == ADVISOR:
                board.advisor_count[moving_color ^ 1] += 1
            elif captured % PIECES_PER_SIDE == ELEPHANT:
                board.elephant_count[moving_color ^ 1] += 1
            if captured == CANNON:
                board.cannon_balance += 1
            elif captured == PIECES_PER_SIDE + CANNON:
                board.cannon_balance -= 1
    if board.nnue != NULL and undo.nnue_flip:
        nnue_refresh(board.nnue, board)
        board.nnue.refreshes += 1


cdef inline void make_null(Board* board, Undo* undo) noexcept nogil:
    undo.move = NO_MOVE
    undo.captured = -1
    undo.side = board.side
    undo.halfmove_clock = board.halfmove_clock
    undo.fullmove_number = board.fullmove_number
    undo.hash = board.hash
    undo.nnue_flip = 0
    board.halfmove_clock += 1
    if board.side == BLACK:
        board.fullmove_number += 1
    board.side ^= 1
    board.hash ^= ZOBRIST_SIDE


cdef inline void unmake_null(Board* board, Undo* undo) noexcept nogil:
    board.side = undo.side
    board.halfmove_clock = undo.halfmove_clock
    board.fullmove_number = undo.fullmove_number
    board.hash = undo.hash


cdef inline int _unblocked_horse_legs(Board* board, int color) noexcept nogil:
    cdef uint64_t horses
    cdef int word
    cdef int square_index
    cdef int direction
    cdef int leg
    cdef int total = 0

    for word in range(2):
        horses = board.pieces[color * PIECES_PER_SIDE + HORSE][word]
        while horses:
            square_index = cc_ctz64(horses) + word * 64
            horses &= horses - 1
            for direction in range(4):
                leg = HORSE_LEG[color][square_index][direction]
                if leg == 255:
                    break
                if board.square_piece[leg] < 0:
                    total += 1
    return total


cdef inline int _rook_open_directions(Board* board, int color) noexcept nogil:
    cdef uint64_t rooks
    cdef int word
    cdef int square_index
    cdef int direction
    cdef int target
    cdef int total = 0

    for word in range(2):
        rooks = board.pieces[color * PIECES_PER_SIDE + ROOK][word]
        while rooks:
            square_index = cc_ctz64(rooks) + word * 64
            rooks &= rooks - 1
            for direction in range(4):
                if RAY_COUNT[square_index][direction] == 0:
                    continue
                target = RAY_SQUARE[square_index][direction][0]
                if board.square_piece[target] < 0:
                    total += 1
    return total


cdef inline int32_t phase_weight(int32_t major_score) noexcept nogil:
    if major_score >= PHASE_FULL_MAJOR_SCORE:
        return 0
    if major_score <= 0:
        return PHASE_MAX_WEIGHT
    return PHASE_FULL_MAJOR_SCORE - major_score


cdef inline int32_t side_group_bonus(Board* board, int color) noexcept nogil:
    cdef int32_t pawn_bonus = PAWN_GROUP_BONUS[board.pawn_count[color]]
    cdef int32_t defense_bonus = 0
    cdef int advisors = board.advisor_count[color]
    cdef int elephants = board.elephant_count[color]
    if advisors == 2:
        defense_bonus += ADVISOR_PAIR_BONUS
    if elephants == 2:
        defense_bonus += ELEPHANT_PAIR_BONUS
    if advisors == 2 and elephants == 2:
        defense_bonus += FULL_DEFENSE_BONUS
    if defense_bonus > pawn_bonus:
        return defense_bonus
    return pawn_bonus


cdef inline int32_t phase_delta_score(Board* board) noexcept nogil:
    cdef int32_t weight
    cdef int32_t delta
    cdef int32_t product
    delta = (
        board.pawn_delta
        + side_group_bonus(board, RED)
        - side_group_bonus(board, BLACK)
    )
    if delta == 0:
        return 0
    weight = phase_weight(board.major_score)
    if weight == 0:
        return 0
    product = delta * weight
    if product >= 0:
        return product // PHASE_MAX_WEIGHT
    return -((-product) // PHASE_MAX_WEIGHT)


cdef inline int32_t palace_blocker_penalty(Board* board, int color) noexcept nogil:
    cdef int king = king_square(board, color)
    cdef int base = color * PIECES_PER_SIDE
    cdef int32_t count
    cdef int32_t scale
    cdef uint64_t blockers_low = (
        board.pieces[base + ROOK][0]
        | board.pieces[base + HORSE][0]
        | board.pieces[base + CANNON][0]
    )
    cdef uint64_t blockers_high = (
        board.pieces[base + ROOK][1]
        | board.pieces[base + HORSE][1]
        | board.pieces[base + CANNON][1]
    )
    count = (
        cc_popcount64(blockers_low & KING_TARGETS[color][king][0])
        + cc_popcount64(blockers_high & KING_TARGETS[color][king][1])
    )
    if count == 0 or board.major_score <= 0:
        return 0
    scale = board.major_score
    if scale > PHASE_FULL_MAJOR_SCORE:
        scale = PHASE_FULL_MAJOR_SCORE
    return count * PALACE_BLOCKER_PENALTY * scale // PHASE_FULL_MAJOR_SCORE


cdef inline int32_t evaluate_board(Board* board) noexcept nogil:
    cdef int32_t reduction
    cdef int32_t total
    cdef float score
    cdef double rounded
    if board.nnue != NULL:
        score = nnue_forward(board.nnue, board, board.side)
        rounded = nearbyint(<double>score)
        if rounded > NNUE_SCORE_LIMIT:
            return NNUE_SCORE_LIMIT
        if rounded < -NNUE_SCORE_LIMIT:
            return -NNUE_SCORE_LIMIT
        return <int32_t>rounded
    total = board.eval_linear
    total += 10 * (
        _unblocked_horse_legs(board, RED)
        - _unblocked_horse_legs(board, BLACK)
    )
    total += 8 * (
        _rook_open_directions(board, RED)
        - _rook_open_directions(board, BLACK)
    )
    total += (
        palace_blocker_penalty(board, BLACK)
        - palace_blocker_penalty(board, RED)
    )
    if board.cannon_balance:
        reduction = (50 * (12 - board.phase_pieces) + 6) // 12
        total -= reduction * board.cannon_balance
    total += phase_delta_score(board)
    if board.side == RED:
        return total
    return -total
