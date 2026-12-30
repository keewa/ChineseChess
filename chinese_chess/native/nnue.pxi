cdef inline int nnue_local_square(
    int square_index,
    int perspective,
    int mirrored,
) noexcept nogil:
    cdef int local_square
    if perspective == RED:
        local_square = square_index
    else:
        local_square = SQUARE_COUNT - 1 - square_index
    if mirrored:
        local_square = (
            (local_square // BOARD_WIDTH) * BOARD_WIDTH
            + BOARD_WIDTH - 1
            - local_square % BOARD_WIDTH
        )
    return local_square


cdef inline uint8_t nnue_wants_mirror(
    Board* board,
    int perspective,
) noexcept nogil:
    cdef int king = king_square(board, perspective)
    cdef int local_col = king % BOARD_WIDTH
    if perspective == BLACK:
        local_col = BOARD_WIDTH - 1 - local_col
    return 1 if local_col == 5 else 0


cdef inline bint nnue_is_relation_piece(int piece) noexcept nogil:
    cdef int piece_type
    if piece < 0:
        return False
    piece_type = piece % PIECES_PER_SIDE
    return (
        piece_type == KING
        or piece_type == HORSE
        or piece_type == ROOK
        or piece_type == CANNON
    )


cdef inline int nnue_relation_target_index(
    int piece_type,
) noexcept nogil:
    if piece_type == ROOK:
        return 0
    if piece_type == HORSE:
        return 1
    if piece_type == CANNON:
        return 2
    if piece_type == KING:
        return 3
    return -1


cdef inline void nnue_record_relation(
    int32_t* counts,
    int attacker_color,
    int target_piece,
    int relation_features,
) noexcept nogil:
    cdef int target_color
    cdef int target_type
    cdef int target_index
    cdef int role
    if target_piece < 0:
        return
    target_color = target_piece // PIECES_PER_SIDE
    target_type = target_piece % PIECES_PER_SIDE
    target_index = nnue_relation_target_index(target_type)
    if target_index < 0:
        return
    if target_color == attacker_color:
        role = 2 + attacker_color
    else:
        role = attacker_color
    if relation_features == RELATION_AGGREGATE_FEATURES:
        counts[role] += 1
    else:
        counts[
            role * RELATION_TARGET_COUNT + target_index
        ] += 1


cdef void nnue_relation_source_counts(
    Board* board,
    int piece,
    int source,
    int32_t* counts,
    int relation_features,
) noexcept nogil:
    cdef int color = piece // PIECES_PER_SIDE
    cdef int piece_type = piece % PIECES_PER_SIDE
    cdef int direction
    cdef int distance
    cdef int target_square
    cdef int target_piece
    cdef int entry
    cdef int word
    cdef int count_width
    cdef uint64_t targets
    cdef bint screen_found
    count_width = (
        RELATION_ROLE_COUNT
        if relation_features == RELATION_AGGREGATE_FEATURES
        else RELATION_MAX_COUNT_WIDTH
    )
    memset(counts, 0, count_width * sizeof(int32_t))
    if piece_type == KING:
        for word in range(2):
            targets = KING_TARGETS[color][source][word]
            while targets:
                target_square = cc_ctz64(targets) + word * 64
                targets &= targets - 1
                if target_square < SQUARE_COUNT:
                    target_piece = board.square_piece[target_square]
                    if target_piece >= 0:
                        nnue_record_relation(
                            counts,
                            color,
                            target_piece,
                            relation_features,
                        )
        for direction in range(2):
            for distance in range(RAY_COUNT[source][direction]):
                target_square = RAY_SQUARE[source][direction][distance]
                target_piece = board.square_piece[target_square]
                if target_piece >= 0:
                    if (
                        distance > 0
                        and target_piece
                        == (color ^ 1) * PIECES_PER_SIDE + KING
                    ):
                        nnue_record_relation(
                            counts,
                            color,
                            target_piece,
                            relation_features,
                        )
                    break
    elif piece_type == HORSE:
        for entry in range(HORSE_COUNT[color][source]):
            if (
                board.square_piece[
                    HORSE_BLOCKER[color][source][entry]
                ]
                >= 0
            ):
                continue
            target_square = HORSE_TARGET[color][source][entry]
            target_piece = board.square_piece[target_square]
            if target_piece >= 0:
                nnue_record_relation(
                    counts,
                    color,
                    target_piece,
                    relation_features,
                )
    elif piece_type == ROOK:
        for direction in range(4):
            for distance in range(RAY_COUNT[source][direction]):
                target_square = RAY_SQUARE[source][direction][distance]
                target_piece = board.square_piece[target_square]
                if target_piece >= 0:
                    nnue_record_relation(
                        counts,
                        color,
                        target_piece,
                        relation_features,
                    )
                    break
    elif piece_type == CANNON:
        for direction in range(4):
            screen_found = False
            for distance in range(RAY_COUNT[source][direction]):
                target_square = RAY_SQUARE[source][direction][distance]
                target_piece = board.square_piece[target_square]
                if target_piece < 0:
                    continue
                if not screen_found:
                    screen_found = True
                    continue
                nnue_record_relation(
                    counts,
                    color,
                    target_piece,
                    relation_features,
                )
                break


cdef inline void nnue_change_relation_weight_row(
    NNUEState* nnue,
    int perspective,
    int row,
    int old_level,
    int new_level,
) noexcept nogil:
    cdef int index
    cdef float* accumulator
    cdef const float* old_weights
    cdef const float* new_weights
    accumulator = nnue.accumulators + perspective * nnue.feature_width
    if old_level == 0:
        new_weights = nnue.feature_weights + (
            row + new_level - 1
        ) * nnue.feature_width
        for index in range(nnue.feature_width):
            accumulator[index] += new_weights[index]
    elif new_level == 0:
        old_weights = nnue.feature_weights + (
            row + old_level - 1
        ) * nnue.feature_width
        for index in range(nnue.feature_width):
            accumulator[index] -= old_weights[index]
    else:
        old_weights = nnue.feature_weights + (
            row + old_level - 1
        ) * nnue.feature_width
        new_weights = nnue.feature_weights + (
            row + new_level - 1
        ) * nnue.feature_width
        for index in range(nnue.feature_width):
            accumulator[index] += (
                new_weights[index] - old_weights[index]
            )


cdef inline void nnue_change_relation_weight_pair(
    NNUEState* nnue,
    int red_row,
    int black_row,
    int old_level,
    int new_level,
) noexcept nogil:
    cdef int index
    cdef int width = nnue.feature_width
    cdef float* red_accumulator = nnue.accumulators
    cdef float* black_accumulator = nnue.accumulators + width
    cdef const float* old_red_weights
    cdef const float* new_red_weights
    cdef const float* old_black_weights
    cdef const float* new_black_weights
    if old_level == 0:
        new_red_weights = nnue.feature_weights + (
            red_row + new_level - 1
        ) * width
        new_black_weights = nnue.feature_weights + (
            black_row + new_level - 1
        ) * width
        for index in range(width):
            red_accumulator[index] += new_red_weights[index]
            black_accumulator[index] += new_black_weights[index]
    elif new_level == 0:
        old_red_weights = nnue.feature_weights + (
            red_row + old_level - 1
        ) * width
        old_black_weights = nnue.feature_weights + (
            black_row + old_level - 1
        ) * width
        for index in range(width):
            red_accumulator[index] -= old_red_weights[index]
            black_accumulator[index] -= old_black_weights[index]
    else:
        old_red_weights = nnue.feature_weights + (
            red_row + old_level - 1
        ) * width
        new_red_weights = nnue.feature_weights + (
            red_row + new_level - 1
        ) * width
        old_black_weights = nnue.feature_weights + (
            black_row + old_level - 1
        ) * width
        new_black_weights = nnue.feature_weights + (
            black_row + new_level - 1
        ) * width
        for index in range(width):
            red_accumulator[index] += (
                new_red_weights[index] - old_red_weights[index]
            )
            black_accumulator[index] += (
                new_black_weights[index] - old_black_weights[index]
            )


cdef inline void nnue_update_relation_weight_row(
    NNUEState* nnue,
    int perspective,
    int row,
    int old_count,
    int new_count,
) noexcept nogil:
    cdef int old_level
    cdef int new_level
    old_level = (
        old_count
        if old_count < RELATION_COUNT_LEVELS
        else RELATION_COUNT_LEVELS
    )
    new_level = (
        new_count
        if new_count < RELATION_COUNT_LEVELS
        else RELATION_COUNT_LEVELS
    )
    if old_level == new_level:
        return
    nnue_change_relation_weight_row(
        nnue,
        perspective,
        row,
        old_level,
        new_level,
    )


cdef void nnue_apply_relation_counts(
    NNUEState* nnue,
    const int32_t* old_counts,
    const int32_t* new_counts,
) noexcept nogil:
    cdef int role
    cdef int target
    cdef int physical_role
    cdef int row
    cdef int black_row
    cdef int old_level
    cdef int new_level
    cdef int32_t old_roles[RELATION_ROLE_COUNT]
    cdef int32_t new_roles[RELATION_ROLE_COUNT]
    if nnue.relation_features == RELATION_AGGREGATE_FEATURES:
        nnue_update_relation_weight_row(
            nnue, RED, 692, old_counts[0], new_counts[0]
        )
        nnue_update_relation_weight_row(
            nnue, RED, 695, old_counts[1], new_counts[1]
        )
        nnue_update_relation_weight_row(
            nnue, RED, 698, old_counts[2], new_counts[2]
        )
        nnue_update_relation_weight_row(
            nnue, RED, 701, old_counts[3], new_counts[3]
        )
        nnue_update_relation_weight_row(
            nnue, BLACK, 692, old_counts[1], new_counts[1]
        )
        nnue_update_relation_weight_row(
            nnue, BLACK, 695, old_counts[0], new_counts[0]
        )
        nnue_update_relation_weight_row(
            nnue, BLACK, 698, old_counts[3], new_counts[3]
        )
        nnue_update_relation_weight_row(
            nnue, BLACK, 701, old_counts[2], new_counts[2]
        )
        return
    for role in range(RELATION_ROLE_COUNT):
        old_roles[role] = 0
        new_roles[role] = 0
        for target in range(RELATION_TARGET_COUNT):
            old_roles[role] += old_counts[
                role * RELATION_TARGET_COUNT + target
            ]
            new_roles[role] += new_counts[
                role * RELATION_TARGET_COUNT + target
            ]
    for physical_role in range(RELATION_ROLE_COUNT):
        old_level = (
            old_roles[physical_role]
            if old_roles[physical_role] < RELATION_COUNT_LEVELS
            else RELATION_COUNT_LEVELS
        )
        new_level = (
            new_roles[physical_role]
            if new_roles[physical_role] < RELATION_COUNT_LEVELS
            else RELATION_COUNT_LEVELS
        )
        if old_level == new_level:
            continue
        nnue_change_relation_weight_pair(
            nnue,
            COMPACT_FEATURE_COUNT
            + physical_role * RELATION_COUNT_LEVELS,
            COMPACT_FEATURE_COUNT
            + (physical_role ^ 1) * RELATION_COUNT_LEVELS,
            old_level,
            new_level,
        )
    if nnue.relation_features != RELATION_WITH_TARGET_FEATURES:
        return
    for physical_role in range(RELATION_ROLE_COUNT):
        for target in range(RELATION_TARGET_COUNT):
            row = (
                COMPACT_FEATURE_COUNT
                + RELATION_AGGREGATE_FEATURES
                + (
                    physical_role * RELATION_TARGET_COUNT + target
                )
                * RELATION_COUNT_LEVELS
            )
            old_level = old_counts[
                physical_role * RELATION_TARGET_COUNT + target
            ]
            new_level = new_counts[
                physical_role * RELATION_TARGET_COUNT + target
            ]
            if old_level >= RELATION_COUNT_LEVELS:
                old_level = RELATION_COUNT_LEVELS
            if new_level >= RELATION_COUNT_LEVELS:
                new_level = RELATION_COUNT_LEVELS
            if old_level == new_level:
                continue
            black_row = (
                COMPACT_FEATURE_COUNT
                + RELATION_AGGREGATE_FEATURES
                + (
                    (physical_role ^ 1) * RELATION_TARGET_COUNT
                    + target
                )
                * RELATION_COUNT_LEVELS
            )
            nnue_change_relation_weight_pair(
                nnue,
                row,
                black_row,
                old_level,
                new_level,
            )


cdef inline int nnue_add_relation_candidate(
    NNUEState* nnue,
    int count,
    int piece,
    int before_square,
    int after_square,
) noexcept nogil:
    cdef int index
    if not nnue_is_relation_piece(piece):
        return count
    for index in range(count):
        if (
            nnue.relation_pieces[index] == piece
            and nnue.relation_before_squares[index] == before_square
        ):
            return count
    if count >= MAX_RELATION_SOURCES:
        return count
    nnue.relation_pieces[count] = piece
    nnue.relation_before_squares[count] = before_square
    nnue.relation_after_squares[count] = after_square
    return count + 1


cdef int nnue_relation_prepare(
    Board* board,
    NNUEState* nnue,
    int32_t move,
) noexcept nogil:
    cdef int piece = move_piece(move)
    cdef int from_square = move_from(move)
    cdef int to_square = move_to(move)
    cdef int captured = board.square_piece[to_square]
    cdef int count = 0
    cdef int change_index
    cdef int changed_square
    cdef int direction
    cdef int distance
    cdef int occupied_seen
    cdef int target_square
    cdef int target_piece
    cdef int color
    cdef int word
    cdef int index
    cdef int count_width
    cdef int count_index
    cdef uint64_t horses
    cdef int32_t contribution[RELATION_MAX_COUNT_WIDTH]
    count = nnue_add_relation_candidate(
        nnue,
        count,
        piece,
        from_square,
        to_square,
    )
    if captured >= 0:
        count = nnue_add_relation_candidate(
            nnue,
            count,
            captured,
            to_square,
            NO_SQUARE,
        )
    for change_index in range(2):
        changed_square = (
            from_square if change_index == 0 else to_square
        )
        for direction in range(4):
            occupied_seen = 0
            for distance in range(
                RAY_COUNT[changed_square][direction]
            ):
                target_square = RAY_SQUARE[
                    changed_square
                ][direction][distance]
                target_piece = board.square_piece[target_square]
                if target_piece < 0:
                    continue
                if (
                    target_square != from_square
                    and target_square != to_square
                ):
                    count = nnue_add_relation_candidate(
                        nnue,
                        count,
                        target_piece,
                        target_square,
                        target_square,
                    )
                occupied_seen += 1
                if occupied_seen >= 2:
                    break
        for color in range(2):
            for word in range(2):
                horses = (
                    board.pieces[color * PIECES_PER_SIDE + HORSE][word]
                    & HORSE_RELATION_SOURCES[changed_square][word]
                )
                while horses:
                    target_square = cc_ctz64(horses) + word * 64
                    horses &= horses - 1
                    if (
                        target_square < SQUARE_COUNT
                        and target_square != from_square
                        and target_square != to_square
                    ):
                        count = nnue_add_relation_candidate(
                            nnue,
                            count,
                            color * PIECES_PER_SIDE + HORSE,
                            target_square,
                            target_square,
                        )
    count_width = (
        RELATION_ROLE_COUNT
        if nnue.relation_features == RELATION_AGGREGATE_FEATURES
        else RELATION_MAX_COUNT_WIDTH
    )
    memset(
        nnue.relation_before_counts,
        0,
        count_width * sizeof(int32_t),
    )
    for index in range(count):
        if (
            board.square_piece[
                nnue.relation_before_squares[index]
            ]
            == nnue.relation_pieces[index]
        ):
            nnue_relation_source_counts(
                board,
                nnue.relation_pieces[index],
                nnue.relation_before_squares[index],
                contribution,
                nnue.relation_features,
            )
            for count_index in range(count_width):
                nnue.relation_before_counts[count_index] += (
                    contribution[count_index]
                )
    return count


cdef void nnue_relation_finish(
    Board* board,
    NNUEState* nnue,
    int source_count,
    int32_t* relation_delta,
) noexcept nogil:
    cdef int index
    cdef int count_width
    cdef int count_index
    cdef int32_t old_counts[RELATION_MAX_COUNT_WIDTH]
    cdef int32_t new_counts[RELATION_MAX_COUNT_WIDTH]
    cdef int32_t contribution[RELATION_MAX_COUNT_WIDTH]
    count_width = (
        RELATION_ROLE_COUNT
        if nnue.relation_features == RELATION_AGGREGATE_FEATURES
        else RELATION_MAX_COUNT_WIDTH
    )
    for count_index in range(count_width):
        old_counts[count_index] = nnue.relation_counts[count_index]
        new_counts[count_index] = (
            old_counts[count_index]
            - nnue.relation_before_counts[count_index]
        )
    for index in range(source_count):
        if (
            nnue.relation_after_squares[index] >= 0
            and board.square_piece[
                nnue.relation_after_squares[index]
            ]
            == nnue.relation_pieces[index]
        ):
            nnue_relation_source_counts(
                board,
                nnue.relation_pieces[index],
                nnue.relation_after_squares[index],
                contribution,
                nnue.relation_features,
            )
            for count_index in range(count_width):
                new_counts[count_index] += contribution[count_index]
    for count_index in range(count_width):
        relation_delta[count_index] = (
            new_counts[count_index] - old_counts[count_index]
        )
    nnue_apply_relation_counts(nnue, old_counts, new_counts)
    for count_index in range(count_width):
        nnue.relation_counts[count_index] = new_counts[count_index]


cdef void nnue_undo_relation_move(
    NNUEState* nnue,
    const int32_t* relation_delta,
) noexcept nogil:
    cdef int count_width
    cdef int count_index
    cdef int32_t old_counts[RELATION_MAX_COUNT_WIDTH]
    cdef int32_t new_counts[RELATION_MAX_COUNT_WIDTH]
    count_width = (
        RELATION_ROLE_COUNT
        if nnue.relation_features == RELATION_AGGREGATE_FEATURES
        else RELATION_MAX_COUNT_WIDTH
    )
    for count_index in range(count_width):
        old_counts[count_index] = nnue.relation_counts[count_index]
        new_counts[count_index] = (
            old_counts[count_index] - relation_delta[count_index]
        )
    nnue_apply_relation_counts(nnue, old_counts, new_counts)
    for count_index in range(count_width):
        nnue.relation_counts[count_index] = new_counts[count_index]


cdef void nnue_refresh_relations(
    NNUEState* nnue,
    Board* board,
) noexcept nogil:
    cdef int piece
    cdef int piece_type
    cdef int word
    cdef int square_index
    cdef int count_width
    cdef int count_index
    cdef uint64_t mask
    cdef int32_t zero_counts[RELATION_MAX_COUNT_WIDTH]
    cdef int32_t contribution[RELATION_MAX_COUNT_WIDTH]
    count_width = (
        RELATION_ROLE_COUNT
        if nnue.relation_features == RELATION_AGGREGATE_FEATURES
        else RELATION_MAX_COUNT_WIDTH
    )
    for count_index in range(count_width):
        zero_counts[count_index] = 0
        nnue.relation_counts[count_index] = 0
    for piece in range(PIECE_TYPE_COUNT):
        piece_type = piece % PIECES_PER_SIDE
        if (
            piece_type != KING
            and piece_type != HORSE
            and piece_type != ROOK
            and piece_type != CANNON
        ):
            continue
        for word in range(2):
            mask = board.pieces[piece][word]
            while mask:
                square_index = cc_ctz64(mask) + word * 64
                mask &= mask - 1
                if square_index < SQUARE_COUNT:
                    nnue_relation_source_counts(
                        board,
                        piece,
                        square_index,
                        contribution,
                        nnue.relation_features,
                    )
                    for count_index in range(count_width):
                        nnue.relation_counts[count_index] += (
                            contribution[count_index]
                        )
    nnue_apply_relation_counts(
        nnue,
        zero_counts,
        nnue.relation_counts,
    )


cdef inline bint nnue_bit_is_set(
    uint64_t low,
    uint64_t high,
    int square_index,
) noexcept nogil:
    if square_index < 64:
        return (low & (<uint64_t>1 << square_index)) != 0
    return (high & (<uint64_t>1 << (square_index - 64))) != 0


cdef inline void nnue_set_attack_bit(
    uint64_t* attacks_low,
    uint64_t* attacks_high,
    int square_index,
) noexcept nogil:
    if square_index < 64:
        attacks_low[0] |= <uint64_t>1 << square_index
    else:
        attacks_high[0] |= (
            <uint64_t>1 << (square_index - 64)
        )


cdef void nnue_relation_source_bitboard(
    Board* board,
    int piece,
    int source,
    int32_t* counts,
) noexcept nogil:
    cdef int color = piece // PIECES_PER_SIDE
    cdef int piece_type = piece % PIECES_PER_SIDE
    cdef int direction
    cdef int leg
    cdef int first
    cdef int second
    cdef int target_type
    cdef int target_index
    cdef uint64_t occupancy_low = (
        board.color_mask[RED][0] | board.color_mask[BLACK][0]
    )
    cdef uint64_t occupancy_high = (
        board.color_mask[RED][1] | board.color_mask[BLACK][1]
    )
    cdef uint64_t ray_low
    cdef uint64_t ray_high
    cdef uint64_t attacks_low = 0
    cdef uint64_t attacks_high = 0
    cdef uint64_t own_low
    cdef uint64_t own_high
    cdef uint64_t enemy_low
    cdef uint64_t enemy_high
    cdef int own_count
    cdef int enemy_count
    if piece_type == KING:
        attacks_low = KING_TARGETS[color][source][0]
        attacks_high = KING_TARGETS[color][source][1]
        for direction in range(2):
            ray_low = occupancy_low & RAY_MASK[source][direction][0]
            ray_high = occupancy_high & RAY_MASK[source][direction][1]
            first = ray_nearest_square(
                ray_low,
                ray_high,
                direction == 0,
            )
            if (
                first >= 0
                and first != RAY_SQUARE[source][direction][0]
                and board.square_piece[first]
                == (color ^ 1) * PIECES_PER_SIDE + KING
            ):
                nnue_set_attack_bit(
                    &attacks_low,
                    &attacks_high,
                    first,
                )
    elif piece_type == HORSE:
        for leg in range(HORSE_LEG_COUNT[source]):
            if board.square_piece[
                HORSE_LEG_SQUARE[source][leg]
            ] < 0:
                attacks_low |= HORSE_LEG_ATTACKS[source][leg][0]
                attacks_high |= HORSE_LEG_ATTACKS[source][leg][1]
    elif piece_type == ROOK:
        for direction in range(4):
            ray_low = occupancy_low & RAY_MASK[source][direction][0]
            ray_high = occupancy_high & RAY_MASK[source][direction][1]
            first = ray_nearest_square(
                ray_low,
                ray_high,
                direction == 0 or direction == 2,
            )
            if first >= 0:
                nnue_set_attack_bit(
                    &attacks_low,
                    &attacks_high,
                    first,
                )
    elif piece_type == CANNON:
        for direction in range(4):
            ray_low = occupancy_low & RAY_MASK[source][direction][0]
            ray_high = occupancy_high & RAY_MASK[source][direction][1]
            first = ray_nearest_square(
                ray_low,
                ray_high,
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
            if second >= 0:
                nnue_set_attack_bit(
                    &attacks_low,
                    &attacks_high,
                    second,
                )
    for target_type in range(PIECES_PER_SIDE):
        target_index = nnue_relation_target_index(target_type)
        if target_index < 0:
            continue
        own_low = board.pieces[
            color * PIECES_PER_SIDE + target_type
        ][0]
        own_high = board.pieces[
            color * PIECES_PER_SIDE + target_type
        ][1]
        enemy_low = board.pieces[
            (color ^ 1) * PIECES_PER_SIDE + target_type
        ][0]
        enemy_high = board.pieces[
            (color ^ 1) * PIECES_PER_SIDE + target_type
        ][1]
        own_count = cc_popcount64(attacks_low & own_low)
        enemy_count = cc_popcount64(attacks_high & own_high)
        counts[
            (2 + color) * RELATION_TARGET_COUNT + target_index
        ] += own_count + enemy_count
        own_count = cc_popcount64(attacks_low & enemy_low)
        enemy_count = cc_popcount64(attacks_high & enemy_high)
        counts[
            color * RELATION_TARGET_COUNT + target_index
        ] += own_count + enemy_count


cdef void nnue_relation_counts_bitboard(
    Board* board,
    int relation_features,
    int32_t* counts,
) noexcept nogil:
    cdef int color
    cdef int piece_type
    cdef int piece
    cdef int word
    cdef int source
    cdef int role
    cdef uint64_t mask
    cdef int32_t split_counts[RELATION_MAX_COUNT_WIDTH]
    memset(
        split_counts,
        0,
        RELATION_MAX_COUNT_WIDTH * sizeof(int32_t),
    )
    for color in range(2):
        for piece_type in range(PIECES_PER_SIDE):
            if (
                piece_type != KING
                and piece_type != HORSE
                and piece_type != ROOK
                and piece_type != CANNON
            ):
                continue
            piece = color * PIECES_PER_SIDE + piece_type
            for word in range(2):
                mask = board.pieces[piece][word]
                while mask:
                    source = cc_ctz64(mask) + word * 64
                    mask &= mask - 1
                    if source < SQUARE_COUNT:
                        nnue_relation_source_bitboard(
                            board,
                            piece,
                            source,
                            split_counts,
                        )
    if relation_features == RELATION_AGGREGATE_FEATURES:
        for role in range(RELATION_ROLE_COUNT):
            counts[role] = (
                split_counts[role * RELATION_TARGET_COUNT]
                + split_counts[role * RELATION_TARGET_COUNT + 1]
                + split_counts[role * RELATION_TARGET_COUNT + 2]
                + split_counts[role * RELATION_TARGET_COUNT + 3]
            )
    else:
        for role in range(RELATION_MAX_COUNT_WIDTH):
            counts[role] = split_counts[role]


cdef inline void nnue_add_relation_projection_row(
    NNUEState* nnue,
    int half,
    int local_row,
) noexcept nogil:
    cdef int output_index
    cdef int offset = (
        (half * nnue.relation_features + local_row)
        * nnue.hidden1_width
    )
    cdef const float* projection = (
        nnue.relation_projection + offset
    )
    for output_index in range(nnue.hidden1_width):
        nnue.hidden1[output_index] += projection[output_index]


cdef void nnue_add_relation_hidden(
    NNUEState* nnue,
    Board* board,
    int side,
) noexcept nogil:
    cdef int perspective
    cdef int half
    cdef int role
    cdef int physical_role
    cdef int target
    cdef int count
    cdef int level
    cdef int local_row
    cdef int32_t counts[RELATION_MAX_COUNT_WIDTH]
    nnue_relation_counts_bitboard(
        board,
        nnue.relation_features,
        counts,
    )
    for perspective in range(2):
        half = 0 if perspective == side else 1
        for role in range(RELATION_ROLE_COUNT):
            physical_role = role if perspective == RED else role ^ 1
            if (
                nnue.relation_features
                == RELATION_AGGREGATE_FEATURES
            ):
                count = counts[physical_role]
            else:
                count = 0
                for target in range(RELATION_TARGET_COUNT):
                    count += counts[
                        physical_role * RELATION_TARGET_COUNT + target
                    ]
            if count <= 0:
                continue
            level = (
                count
                if count < RELATION_COUNT_LEVELS
                else RELATION_COUNT_LEVELS
            )
            local_row = (
                role * RELATION_COUNT_LEVELS + level - 1
            )
            nnue_add_relation_projection_row(
                nnue,
                half,
                local_row,
            )
        if nnue.relation_features != RELATION_WITH_TARGET_FEATURES:
            continue
        for role in range(RELATION_ROLE_COUNT):
            physical_role = role if perspective == RED else role ^ 1
            for target in range(RELATION_TARGET_COUNT):
                count = counts[
                    physical_role * RELATION_TARGET_COUNT + target
                ]
                if count <= 0:
                    continue
                level = (
                    count
                    if count < RELATION_COUNT_LEVELS
                    else RELATION_COUNT_LEVELS
                )
                local_row = (
                    RELATION_AGGREGATE_FEATURES
                    + (
                        role * RELATION_TARGET_COUNT + target
                    )
                    * RELATION_COUNT_LEVELS
                    + level
                    - 1
                )
                nnue_add_relation_projection_row(
                    nnue,
                    half,
                    local_row,
                )


cdef inline void nnue_add_piece(
    NNUEState* nnue,
    int piece,
    int square_index,
    float direction,
) noexcept nogil:
    cdef int color = piece // PIECES_PER_SIDE
    cdef int piece_type = piece % PIECES_PER_SIDE
    cdef int width = nnue.feature_width
    cdef int red_local_piece = piece_type if color == RED else PIECES_PER_SIDE + piece_type
    cdef int black_local_piece = piece_type if color == BLACK else PIECES_PER_SIDE + piece_type
    cdef int red_local_square = nnue_local_square(
        square_index,
        RED,
        nnue.mirrored[RED],
    )
    cdef int black_local_square = nnue_local_square(
        square_index,
        BLACK,
        nnue.mirrored[BLACK],
    )
    cdef int red_row
    cdef int black_row
    cdef const float* red_weights
    cdef const float* black_weights
    cdef float* red_accumulator = nnue.accumulators
    cdef float* black_accumulator = nnue.accumulators + width
    red_row = NNUE_COMPACT_INDEX[red_local_piece][red_local_square]
    black_row = NNUE_COMPACT_INDEX[black_local_piece][black_local_square]
    if red_row >= 0 and black_row >= 0:
        red_weights = nnue.feature_weights + red_row * width
        black_weights = nnue.feature_weights + black_row * width
        cc_nnue_add_two_rows(
            red_accumulator,
            red_weights,
            black_accumulator,
            black_weights,
            width,
            direction,
        )
    elif red_row >= 0:
        red_weights = nnue.feature_weights + red_row * width
        cc_nnue_add_row(
            red_accumulator,
            red_weights,
            width,
            direction,
        )
    elif black_row >= 0:
        black_weights = nnue.feature_weights + black_row * width
        cc_nnue_add_row(
            black_accumulator,
            black_weights,
            width,
            direction,
        )


cdef void nnue_refresh(NNUEState* nnue, Board* board) noexcept nogil:
    cdef int piece
    cdef int word
    cdef int square_index
    cdef uint64_t mask
    nnue.mirrored[RED] = nnue_wants_mirror(board, RED)
    nnue.mirrored[BLACK] = nnue_wants_mirror(board, BLACK)
    memset(nnue.accumulators, 0, 2 * nnue.feature_width * sizeof(float))
    for piece in range(PIECE_TYPE_COUNT):
        for word in range(2):
            mask = board.pieces[piece][word]
            while mask:
                square_index = cc_ctz64(mask) + word * 64
                if square_index < SQUARE_COUNT:
                    nnue_add_piece(nnue, piece, square_index, 1.0)
                mask &= mask - 1


cdef float nnue_forward(
    NNUEState* nnue,
    Board* board,
    int side,
) noexcept nogil:
    cdef int width = nnue.feature_width
    cdef int hidden1_width = nnue.hidden1_width
    cdef int hidden2_width = nnue.hidden2_width
    cdef const float* first = nnue.accumulators
    cdef const float* second = nnue.accumulators + width
    cdef int index
    cdef int output_index
    cdef float input_value
    cdef float total
    if side == BLACK:
        first = nnue.accumulators + width
        second = nnue.accumulators
    cc_nnue_initialize(nnue.hidden1, nnue.hidden1_bias, hidden1_width)
    cc_nnue_accumulate(
        nnue.hidden1,
        first,
        nnue.hidden1_weights,
        width,
        hidden1_width,
    )
    cc_nnue_accumulate(
        nnue.hidden1,
        second,
        nnue.hidden1_weights + width * hidden1_width,
        width,
        hidden1_width,
    )
    if nnue.relation_features:
        nnue_add_relation_hidden(nnue, board, side)
    for output_index in range(hidden1_width):
        if nnue.hidden1[output_index] < 0.0:
            nnue.hidden1[output_index] = 0.0
    cc_nnue_initialize(nnue.hidden2, nnue.hidden2_bias, hidden2_width)
    cc_nnue_accumulate(
        nnue.hidden2,
        nnue.hidden1,
        nnue.hidden2_weights,
        hidden1_width,
        hidden2_width,
    )
    for output_index in range(hidden2_width):
        if nnue.hidden2[output_index] < 0.0:
            nnue.hidden2[output_index] = 0.0
    total = nnue.output_bias[0]
    for index in range(hidden2_width):
        total += nnue.hidden2[index] * nnue.output_weights[index]
    return total


cdef void nnue_configure(NNUEState* nnue, object nnue_model) except *:
    cdef int feature_width = <int>nnue_model[0]
    cdef int hidden1_width = <int>nnue_model[1]
    cdef int hidden2_width = <int>nnue_model[2]
    cdef int feature_version
    cdef int relation_features
    cdef int feature_count
    cdef int local_row
    cdef int half
    cdef int hidden_index
    cdef int weight_index
    cdef int row
    cdef float total
    cdef const float[::1] feature_buffer
    cdef const float[::1] hidden1_weights_buffer
    cdef const float[::1] hidden1_bias_buffer
    cdef const float[::1] hidden2_weights_buffer
    cdef const float[::1] hidden2_bias_buffer
    cdef const float[::1] output_weights_buffer
    cdef const float[::1] output_bias_buffer
    if len(nnue_model) != 12:
        raise ValueError("NNUE model buffer count does not match")
    feature_version = <int>nnue_model[10]
    relation_features = <int>nnue_model[11]
    if (
        feature_width < 1
        or hidden1_width < 1
        or hidden2_width < 1
    ):
        raise ValueError("NNUE widths must be positive")
    if feature_version != COMPACT_FEATURE_VERSION:
        raise ValueError("unsupported NNUE feature version")
    if relation_features not in (0, RELATION_AGGREGATE_FEATURES):
        raise ValueError("unsupported NNUE relation block")
    feature_count = COMPACT_FEATURE_COUNT + relation_features
    feature_buffer = nnue_model[3]
    hidden1_weights_buffer = nnue_model[4]
    hidden1_bias_buffer = nnue_model[5]
    hidden2_weights_buffer = nnue_model[6]
    hidden2_bias_buffer = nnue_model[7]
    output_weights_buffer = nnue_model[8]
    output_bias_buffer = nnue_model[9]
    if (
        len(feature_buffer) != feature_count * feature_width
        or len(hidden1_weights_buffer)
        != 2 * feature_width * hidden1_width
        or len(hidden1_bias_buffer) != hidden1_width
        or len(hidden2_weights_buffer) != hidden1_width * hidden2_width
        or len(hidden2_bias_buffer) != hidden2_width
        or len(output_weights_buffer) != hidden2_width
        or len(output_bias_buffer) != 1
    ):
        raise ValueError("NNUE weight buffers do not match model widths")
    nnue.feature_version = feature_version
    nnue.relation_features = relation_features
    nnue.feature_width = feature_width
    nnue.input_width = 2 * feature_width
    nnue.hidden1_width = hidden1_width
    nnue.hidden2_width = hidden2_width
    nnue.feature_weights = &feature_buffer[0]
    nnue.hidden1_weights = &hidden1_weights_buffer[0]
    nnue.hidden1_bias = &hidden1_bias_buffer[0]
    nnue.hidden2_weights = &hidden2_weights_buffer[0]
    nnue.hidden2_bias = &hidden2_bias_buffer[0]
    nnue.output_weights = &output_weights_buffer[0]
    nnue.output_bias = &output_bias_buffer[0]
    nnue.accumulators = <float*>calloc(2 * feature_width, sizeof(float))
    nnue.hidden1 = <float*>calloc(hidden1_width, sizeof(float))
    nnue.hidden2 = <float*>calloc(hidden2_width, sizeof(float))
    if (
        nnue.accumulators == NULL
        or nnue.hidden1 == NULL
        or nnue.hidden2 == NULL
    ):
        raise MemoryError()
    if relation_features:
        nnue.relation_projection = <float*>calloc(
            2 * relation_features * hidden1_width,
            sizeof(float),
        )
        if nnue.relation_projection == NULL:
            raise MemoryError()
        for local_row in range(relation_features):
            row = COMPACT_FEATURE_COUNT + local_row
            for half in range(2):
                for hidden_index in range(hidden1_width):
                    total = 0.0
                    for weight_index in range(feature_width):
                        total += (
                            nnue.feature_weights[
                                row * feature_width + weight_index
                            ]
                            * nnue.hidden1_weights[
                                (
                                    half * feature_width
                                    + weight_index
                                )
                                * hidden1_width
                                + hidden_index
                            ]
                        )
                    nnue.relation_projection[
                        (
                            half * relation_features + local_row
                        )
                        * hidden1_width
                        + hidden_index
                    ] = total
