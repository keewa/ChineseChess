from __future__ import annotations

import argparse
import statistics
import time
from typing import List, NamedTuple, Optional, Sequence

import numpy as np

from .layout import (
    PIECES_PER_SIDE,
    PIECE_TYPE_COUNT,
    SQUARE_COUNT,
    iter_bits,
)
from .position import Move, Position, START_FEN

PROTOTYPE_WIDTH = 128
FEATURES_PER_PERSPECTIVE = PIECE_TYPE_COUNT * SQUARE_COUNT
FEATURE_COUNT = FEATURES_PER_PERSPECTIVE * 2
CAPTURE_POSITION_FEN = (
    "CRH1k1e2/3ca4/4ea3/9/2hr5/9/9/4E4/4A4/4KA3 w - - 0 1"
)


def perspective_feature(
    perspective: int,
    piece: int,
    square_index: int,
) -> int:
    if perspective == 0:
        local_piece = piece
        local_square = square_index
    else:
        local_piece = (
            (piece // PIECES_PER_SIDE ^ 1) * PIECES_PER_SIDE
            + piece % PIECES_PER_SIDE
        )
        local_square = SQUARE_COUNT - 1 - square_index
    return (
        perspective * FEATURES_PER_PERSPECTIVE
        + local_piece * SQUARE_COUNT
        + local_square
    )


class InferencePrototype:
    def __init__(self, seed: int = 0) -> None:
        random = np.random.default_rng(seed)
        self.feature_weights = random.normal(
            0.0,
            0.05,
            (FEATURE_COUNT, PROTOTYPE_WIDTH),
        ).astype(np.float32)
        self.accumulators = np.zeros(
            (2, PROTOTYPE_WIDTH),
            dtype=np.float32,
        )
        self.hidden_weights = random.normal(
            0.0,
            0.1,
            (PROTOTYPE_WIDTH * 2, 16),
        ).astype(np.float32)
        self.hidden_bias = np.zeros(16, dtype=np.float32)
        self.output_weights = random.normal(
            0.0,
            0.1,
            (16, 32),
        ).astype(np.float32)
        self.output_bias = np.zeros(32, dtype=np.float32)
        self.final_weights = random.normal(
            0.0,
            0.1,
            (32, 1),
        ).astype(np.float32)
        self.final_bias = np.zeros(1, dtype=np.float32)

    def reset(self, position: Position) -> None:
        self.accumulators.fill(0.0)
        for piece, mask in enumerate(position.pieces):
            for square_index in iter_bits(mask):
                self._update_piece(piece, square_index, 1.0)

    def _update_piece(
        self,
        piece: int,
        square_index: int,
        direction: float,
    ) -> None:
        ids = [
            perspective_feature(0, piece, square_index),
            perspective_feature(1, piece, square_index),
        ]
        if direction > 0.0:
            self.accumulators += self.feature_weights[ids]
        else:
            self.accumulators -= self.feature_weights[ids]

    def apply_move(
        self,
        move: Move,
        captured: Optional[int],
        reverse: bool = False,
    ) -> None:
        source = move.to_square if reverse else move.from_square
        destination = move.from_square if reverse else move.to_square
        if reverse and captured is not None:
            self._update_piece(captured, move.to_square, 1.0)
        elif not reverse and captured is not None:
            self._update_piece(captured, move.to_square, -1.0)
        self._update_piece(move.piece, source, -1.0)
        self._update_piece(move.piece, destination, 1.0)

    def score(self) -> float:
        x = self.accumulators.reshape(-1)
        hidden = np.maximum(x @ self.hidden_weights + self.hidden_bias, 0.0)
        output = np.maximum(
            hidden @ self.output_weights + self.output_bias,
            0.0,
        )
        return float((output @ self.final_weights + self.final_bias)[0])


class InferenceCost(NamedTuple):
    move_kind: str
    iterations: int
    repeats: int
    nanoseconds_per_node: float


def _select_moves(kind: str) -> tuple[Position, Move, Optional[int]]:
    if kind == "quiet":
        position = Position.from_fen(START_FEN)
        move = next(
            move
            for move in position.legal_moves()
            if position.piece_at(move.to_square) is None
        )
        return position, move, None
    position = Position.from_fen(CAPTURE_POSITION_FEN)
    move = next(
        move
        for move in position.legal_moves()
        if position.piece_at(move.to_square) is not None
    )
    return position, move, position.piece_at(move.to_square)


def measure_inference_cost(
    move_kind: str,
    iterations: int = 50_000,
    repeats: int = 5,
    seed: int = 0,
) -> InferenceCost:
    if move_kind not in ("quiet", "capture"):
        raise ValueError("move kind must be quiet or capture")
    if iterations < 1 or repeats < 1:
        raise ValueError("iterations and repeats must be positive")
    position, move, captured = _select_moves(move_kind)
    durations: List[float] = []
    for repeat_index in range(repeats):
        prototype = InferencePrototype(seed + repeat_index)
        prototype.reset(position)
        started = time.perf_counter_ns()
        for index in range(iterations):
            prototype.apply_move(move, captured, reverse=bool(index & 1))
            prototype.score()
        elapsed = time.perf_counter_ns() - started
        durations.append(elapsed / iterations)
    return InferenceCost(
        move_kind,
        iterations,
        repeats,
        statistics.median(durations),
    )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure the small NNUE inference prototype",
    )
    parser.add_argument("--iterations", type=_positive_int, default=50_000)
    parser.add_argument("--repeat", type=_positive_int, default=5)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    print(
        (
            "prototype features {} width {} "
            "(experimental, not the training schema)"
        ).format(FEATURE_COUNT, PROTOTYPE_WIDTH)
    )
    for kind in ("quiet", "capture"):
        cost = measure_inference_cost(
            kind,
            iterations=args.iterations,
            repeats=args.repeat,
        )
        per_second = 1_000_000_000 / cost.nanoseconds_per_node
        print(
            "{} move update plus score: {:.2f} us/node, {:.0f} nodes/s"
            .format(
                kind,
                cost.nanoseconds_per_node / 1_000,
                per_second,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
