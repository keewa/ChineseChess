from __future__ import annotations

from typing import Optional, Protocol, Tuple

from .layout import (
    ADVISOR,
    BLACK,
    BOARD_HEIGHT,
    BOARD_WIDTH,
    CANNON,
    ELEPHANT,
    HORSE,
    KING,
    PAWN,
    PIECES_PER_SIDE,
    RED,
    ROOK,
)
from .position import Move, Position

PIECE_VALUES = (
    0,
    180,
    180,
    400,
    900,
    450,
    100,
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


def evaluate(position: Position) -> int:
    total = 0
    for piece, mask in enumerate(position.pieces):
        values = PIECE_SQUARE_VALUES[piece]
        while mask:
            bit = mask & -mask
            total += values[bit.bit_length() - 1]
            mask ^= bit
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
