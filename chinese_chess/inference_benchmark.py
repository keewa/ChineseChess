from __future__ import annotations

import argparse
import statistics
import time
from typing import List, NamedTuple, Optional, Sequence

from .nnue import FEATURE_COUNT, NNUEEvaluator, NNUEModel
from .nnue.model import FEATURE_WIDTH
from .position import Move, Position, START_FEN

CAPTURE_POSITION_FEN = (
    "CRH1k1e2/3ca4/4ea3/9/2hr5/9/9/4E4/4A4/4KA3 w - - 0 1"
)


class InferenceCost(NamedTuple):
    move_kind: str
    iterations: int
    repeats: int
    nanoseconds_per_node: float
    minimum_nanoseconds: float
    maximum_nanoseconds: float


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


def _exercise_context(
    model: NNUEModel,
    context,
    position: Position,
    move: Move,
    captured: Optional[int],
    iterations: int,
) -> None:
    after_side = position.side ^ 1
    for index in range(iterations):
        if index & 1:
            context.pop()
            model.score(context.accumulators, position.side)
        else:
            context.push(move, captured)
            model.score(context.accumulators, after_side)


def measure_inference_cost(
    move_kind: str,
    iterations: int = 50_000,
    repeats: int = 5,
    seed: int = 0,
    warmup_iterations: int = 2_000,
) -> InferenceCost:
    if move_kind not in ("quiet", "capture"):
        raise ValueError("move kind must be quiet or capture")
    if iterations < 1 or repeats < 1 or warmup_iterations < 0:
        raise ValueError("invalid iteration or repeat count")
    position, move, captured = _select_moves(move_kind)
    durations: List[float] = []
    for repeat_index in range(repeats):
        model = NNUEModel.random(seed + repeat_index)
        evaluator = NNUEEvaluator(model)
        context = evaluator.new_context(position)
        _exercise_context(
            model,
            context,
            position,
            move,
            captured,
            warmup_iterations,
        )
        context = evaluator.new_context(position)
        started = time.perf_counter_ns()
        _exercise_context(
            model,
            context,
            position,
            move,
            captured,
            iterations,
        )
        elapsed = time.perf_counter_ns() - started
        durations.append(elapsed / iterations)
    return InferenceCost(
        move_kind,
        iterations,
        repeats,
        statistics.median(durations),
        min(durations),
        max(durations),
    )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure NNUE accumulator and forward inference",
    )
    parser.add_argument("--iterations", type=_positive_int, default=50_000)
    parser.add_argument("--repeat", type=_positive_int, default=5)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    print(
        "features {} feature width {} (warm runs)".format(
            FEATURE_COUNT,
            FEATURE_WIDTH,
        )
    )
    for kind in ("quiet", "capture"):
        cost = measure_inference_cost(
            kind,
            iterations=args.iterations,
            repeats=args.repeat,
        )
        per_second = 1_000_000_000 / cost.nanoseconds_per_node
        print(
            (
                "{} move update plus score: median {:.2f} us/node "
                "(range {:.2f}-{:.2f}), {:.0f} nodes/s"
            ).format(
                kind,
                cost.nanoseconds_per_node / 1_000,
                cost.minimum_nanoseconds / 1_000,
                cost.maximum_nanoseconds / 1_000,
                per_second,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
