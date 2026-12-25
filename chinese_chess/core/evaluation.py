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
    _build_table(
        (0, 0, 2, 4, 8, 14, 20, 24, 20, 0),
        (0, 0, 2, 4, 6, 4, 2, 0, 0),
    ),
)

PIECE_SQUARE_VALUES = tuple(
    tuple(
        (1 if piece // PIECES_PER_SIDE == RED else -1)
        * (
            PIECE_VALUES[piece % PIECES_PER_SIDE]
            + POSITION_TABLES[piece % PIECES_PER_SIDE][
                (
                    square_index // BOARD_WIDTH
                    if piece // PIECES_PER_SIDE == RED
                    else BOARD_HEIGHT - 1 - square_index // BOARD_WIDTH
                )
                * BOARD_WIDTH
                + square_index % BOARD_WIDTH
            ]
        )
        for square_index in range(BOARD_HEIGHT * BOARD_WIDTH)
    )
    for piece in range(PIECES_PER_SIDE * 2)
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
    identifier = "material_position_v1"
    stateful = False

    def new_context(self, position: Position) -> EvaluationContext:
        return _BaselineEvaluationContext()


BASELINE_EVALUATOR = BaselineEvaluator()
