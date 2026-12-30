from __future__ import annotations

from typing import Optional, Protocol, Tuple

from chinese_chess.core.layout import (
    ADVISOR,
    BLACK,
    BOARD_HEIGHT,
    BOARD_WIDTH,
    CANNON,
    ELEPHANT,
    HORSE,
    HORSE_TARGETS,
    KING,
    PAWN,
    PIECES_PER_SIDE,
    RAYS,
    RED,
    ROOK,
)
from chinese_chess.core.position import Move, Position

PIECE_VALUES = (
    0,
    180,
    180,
    400,
    900,
    450,
    100,
)

HORSE_LEG_BONUS = 10
ROOK_OPEN_DIRECTION_BONUS = 8

MAJOR_PIECE_TYPES = (HORSE, ROOK, CANNON)
MAJOR_PHASE_VALUES = tuple(
    PIECE_VALUES[piece_type] // 10
    if piece_type in MAJOR_PIECE_TYPES
    else 0
    for piece_type in range(PIECES_PER_SIDE)
)
PHASE_FULL_MAJOR_SCORE = 700
PHASE_MIDGAME_THRESHOLD = 560
PHASE_ENDGAME_THRESHOLD = 280
PHASE_MAX_WEIGHT = 16

PAWN_MIDGAME_TABLE = (
    (100, 100, 100, 100, 100, 100, 100, 100, 100),
    (100, 100, 100, 100, 100, 100, 100, 100, 100),
    (100, 100, 100, 100, 100, 100, 100, 100, 100),
    (104, 104, 106, 108, 110, 108, 106, 104, 104),
    (108, 109, 111, 113, 115, 113, 111, 109, 108),
    (116, 117, 119, 122, 125, 122, 119, 117, 116),
    (120, 122, 125, 128, 131, 128, 125, 122, 120),
    (122, 125, 130, 134, 137, 134, 130, 125, 122),
    (123, 128, 134, 139, 144, 139, 134, 128, 123),
    (100, 100, 100, 100, 100, 100, 100, 100, 100),
)

PAWN_ENDGAME_TABLE = (
    (100, 100, 100, 100, 100, 100, 100, 100, 100),
    (100, 100, 100, 100, 100, 100, 100, 100, 100),
    (100, 100, 100, 100, 100, 100, 100, 100, 100),
    (152, 155, 159, 162, 164, 162, 159, 155, 152),
    (168, 171, 175, 178, 180, 178, 175, 171, 168),
    (192, 195, 199, 202, 204, 202, 199, 195, 192),
    (220, 223, 227, 230, 232, 230, 227, 223, 220),
    (246, 249, 253, 256, 258, 256, 253, 249, 246),
    (270, 275, 281, 286, 290, 286, 281, 275, 270),
    (100, 100, 100, 100, 100, 100, 100, 100, 100),
)


def _flatten_table(table: Tuple[Tuple[int, ...], ...]) -> Tuple[int, ...]:
    return tuple(value for row in table for value in row)


PAWN_MIDGAME_VALUES = _flatten_table(PAWN_MIDGAME_TABLE)
PAWN_ENDGAME_VALUES = _flatten_table(PAWN_ENDGAME_TABLE)
PAWN_PHASE_DELTAS = tuple(
    endgame - midgame
    for midgame, endgame in zip(PAWN_MIDGAME_VALUES, PAWN_ENDGAME_VALUES)
)
SQUARE_MIRROR = tuple(
    (BOARD_HEIGHT - 1 - index // BOARD_WIDTH) * BOARD_WIDTH
    + index % BOARD_WIDTH
    for index in range(BOARD_HEIGHT * BOARD_WIDTH)
)


def _build_table(
    row_bonus: Tuple[int, ...],
    file_bonus: Tuple[int, ...],
) -> Tuple[int, ...]:
    return tuple(
        row_bonus[row] + file_bonus[col]
        for row in range(BOARD_HEIGHT)
        for col in range(BOARD_WIDTH)
    )


POSITION_TABLES = (
    _build_table(
        (0, 0, 2, 2, 2, 2, 2, 0, 0, 0),
        (0, 0, 2, 2, 4, 2, 2, 0, 0),
    ),
    _build_table(
        (2, 4, 6, 0, 0, 0, 0, 0, 0, 0),
        (0, 0, 0, 2, 4, 2, 0, 0, 0),
    ),
    _build_table(
        (2, 4, 6, 4, 2, 0, 0, 0, 0, 0),
        (0, 0, 3, 2, 5, 2, 3, 0, 0),
    ),
    _build_table(
        (0, 1, 2, 4, 6, 8, 6, 4, 2, 0),
        (-8, -4, 0, 4, 8, 4, 0, -4, -8),
    ),
    _build_table(
        (0, 0, 2, 4, 6, 6, 6, 4, 2, 0),
        (-4, -2, 0, 2, 4, 2, 0, -2, -4),
    ),
    _build_table(
        (0, 1, 2, 4, 6, 4, 2, 1, 0, 0),
        (-6, -3, 0, 3, 6, 3, 0, -3, -6),
    ),
)


def _piece_square_values(piece: int) -> Tuple[int, ...]:
    piece_type = piece % PIECES_PER_SIDE
    sign = 1 if piece // PIECES_PER_SIDE == RED else -1
    return tuple(
        sign * (
            (
                PAWN_MIDGAME_VALUES[square_index]
                if sign > 0
                else PAWN_MIDGAME_VALUES[SQUARE_MIRROR[square_index]]
            )
            if piece_type == PAWN
            else (
                PIECE_VALUES[piece_type]
                + POSITION_TABLES[piece_type][
                    square_index
                    if sign > 0
                    else SQUARE_MIRROR[square_index]
                ]
            )
        )
        for square_index in range(BOARD_HEIGHT * BOARD_WIDTH)
    )


PIECE_SQUARE_VALUES = tuple(
    _piece_square_values(piece)
    for piece in range(PIECES_PER_SIDE * 2)
)

PAWN_PHASE_DELTA_VALUES = tuple(
    tuple(
        (
            PAWN_PHASE_DELTAS[square_index]
            if piece == PAWN
            else (
                -PAWN_PHASE_DELTAS[SQUARE_MIRROR[square_index]]
                if piece == PIECES_PER_SIDE + PAWN
                else 0
            )
        )
        for square_index in range(BOARD_HEIGHT * BOARD_WIDTH)
    )
    for piece in range(PIECES_PER_SIDE * 2)
)


def phase_weight(major_score: int) -> int:
    if major_score >= PHASE_MIDGAME_THRESHOLD:
        return 0
    if major_score <= PHASE_ENDGAME_THRESHOLD:
        return PHASE_MAX_WEIGHT
    return (
        (PHASE_MIDGAME_THRESHOLD - major_score) * PHASE_MAX_WEIGHT
        // (PHASE_MIDGAME_THRESHOLD - PHASE_ENDGAME_THRESHOLD)
    )


def _unblocked_horse_legs(position: Position, color: int) -> int:
    occupied = position.all_occupied
    count = 0
    horses = position.pieces[color * PIECES_PER_SIDE + HORSE]
    while horses:
        bit = horses & -horses
        square_index = bit.bit_length() - 1
        horses ^= bit
        legs = {
            blocker
            for _, blocker in HORSE_TARGETS[color][square_index]
        }
        count += sum(
            1 for leg in legs if not occupied & (1 << leg)
        )
    return count


def _rook_open_directions(position: Position, color: int) -> int:
    occupied = position.all_occupied
    count = 0
    rooks = position.pieces[color * PIECES_PER_SIDE + ROOK]
    while rooks:
        bit = rooks & -rooks
        square_index = bit.bit_length() - 1
        rooks ^= bit
        count += sum(
            1
            for ray in RAYS[square_index]
            if ray and not occupied & (1 << ray[0])
        )
    return count


def _cannon_phase_adjustment(position: Position) -> int:
    phase_pieces = sum(
        position.pieces[color * PIECES_PER_SIDE + piece_type].bit_count()
        for color in (RED, BLACK)
        for piece_type in (ROOK, HORSE, CANNON)
    )
    cannon_balance = (
        position.pieces[RED * PIECES_PER_SIDE + CANNON].bit_count()
        - position.pieces[BLACK * PIECES_PER_SIDE + CANNON].bit_count()
    )
    reduction = (50 * (12 - phase_pieces) + 6) // 12
    return -reduction * cannon_balance


def _remaining_major_score(position: Position) -> int:
    return sum(
        MAJOR_PHASE_VALUES[piece_type]
        * position.pieces[color * PIECES_PER_SIDE + piece_type].bit_count()
        for color in (RED, BLACK)
        for piece_type in MAJOR_PIECE_TYPES
    )


def _pawn_phase_delta(position: Position) -> int:
    total = 0
    for piece in (PAWN, PIECES_PER_SIDE + PAWN):
        mask = position.pieces[piece]
        while mask:
            bit = mask & -mask
            total += PAWN_PHASE_DELTA_VALUES[piece][bit.bit_length() - 1]
            mask ^= bit
    return total


def _divide_toward_zero(numerator: int, denominator: int) -> int:
    if numerator < 0:
        return -((-numerator) // denominator)
    return numerator // denominator


def evaluate(position: Position) -> int:
    total = 0
    for piece, mask in enumerate(position.pieces):
        values = PIECE_SQUARE_VALUES[piece]
        while mask:
            bit = mask & -mask
            total += values[bit.bit_length() - 1]
            mask ^= bit
    total += HORSE_LEG_BONUS * (
        _unblocked_horse_legs(position, RED)
        - _unblocked_horse_legs(position, BLACK)
    )
    total += ROOK_OPEN_DIRECTION_BONUS * (
        _rook_open_directions(position, RED)
        - _rook_open_directions(position, BLACK)
    )
    total += _cannon_phase_adjustment(position)
    weight = phase_weight(_remaining_major_score(position))
    if weight:
        pawn_delta = _pawn_phase_delta(position)
        if pawn_delta:
            total += _divide_toward_zero(
                pawn_delta * weight,
                PHASE_MAX_WEIGHT,
            )
    return total


def evaluate_for_side(position: Position) -> int:
    score = evaluate(position)
    return score if position.side == RED else -score


class EvaluationContext(Protocol):
    def score_for_side(self, position: Position) -> int:
        ...

    def push(self, move: Move, captured: Optional[int]) -> None:
        ...

    def pop(self) -> None:
        ...


class Evaluator(Protocol):
    identifier: str
    stateful: bool

    def new_context(self, position: Position) -> EvaluationContext:
        ...


class _BaselineEvaluationContext:
    def score_for_side(self, position: Position) -> int:
        return evaluate_for_side(position)

    def push(self, move: Move, captured: Optional[int]) -> None:
        pass

    def pop(self) -> None:
        pass


class BaselineEvaluator:
    identifier = "material_position_v2"
    stateful = False

    def new_context(self, position: Position) -> EvaluationContext:
        return _BaselineEvaluationContext()


BASELINE_EVALUATOR = BaselineEvaluator()
