from __future__ import annotations

import argparse
import statistics
import time
from typing import List, NamedTuple, Optional, Sequence

import numpy as np

from .nnue import FEATURE_COUNT, FEATURE_VERSION, NNUEEvaluator, NNUEModel
from .nnue.features import (
    COMPACT_FEATURE_VERSION,
    COMPACT_SQUARES_BY_LOCAL_PIECE,
    RELATION_FEATURES_PER_PERSPECTIVE,
    RELATION_WITH_WEAK_FEATURES_PER_PERSPECTIVE,
    conditioning_values,
    feature_count_for_version,
)
from .nnue.model import FEATURE_WIDTH, PARAMETER_NAMES
from .position import Move, Position, START_FEN

CAPTURE_POSITION_FEN = (
    "CRH1k1e2/3ca4/4ea3/9/2hr5/9/9/4E4/4A4/4KA3 w - - 0 1"
)
ORIENTATION_POSITION_FEN = (
    "3a1k3/3a5/9/5p3/2R6/9/1N7/6r2/9/3A1K3 w - - 0 1"
)


class InferenceCost(NamedTuple):
    move_kind: str
    feature_version: int
    relation_features: int
    iterations: int
    repeats: int
    nanoseconds_per_node: float
    minimum_nanoseconds: float
    maximum_nanoseconds: float


class SearchCost(NamedTuple):
    feature_version: int
    relation_features: int
    depth: int
    nodes: int
    nanoseconds_per_node: float
    orientation_flips: int
    accumulator_refreshes: int


def _select_moves(kind: str) -> tuple[Position, Move, Optional[int]]:
    if kind == "quiet":
        position = Position.from_fen(START_FEN)
        move = next(
            move
            for move in position.legal_moves()
            if position.piece_at(move.to_square) is None
        )
        return position, move, None
    if kind == "capture":
        position = Position.from_fen(CAPTURE_POSITION_FEN)
        move = next(
            move
            for move in position.legal_moves()
            if position.piece_at(move.to_square) is not None
        )
        return position, move, position.piece_at(move.to_square)
    if kind == "orientation_flip":
        position = Position.from_fen(ORIENTATION_POSITION_FEN)
        move = next(
            move
            for move in position.legal_moves()
            if move.piece % 7 == 0 and move.to_square % 9 == 4
        )
        return position, move, None
    raise ValueError("unknown move kind")


def _exercise_context(
    model: NNUEModel,
    context,
    position: Position,
    move: Move,
    captured: Optional[int],
    iterations: int,
) -> None:
    after_side = position.side ^ 1
    feature_version = model.feature_version
    undo = None
    for index in range(iterations):
        if index & 1:
            context.pop()
            position.pop(undo)
            undo = None
            model.score(
                context.accumulators,
                position.side,
                conditioning_values(
                    position,
                    position.side,
                    feature_version,
                ),
            )
        else:
            undo = position.push(move)
            context.push(move, captured)
            model.score(
                context.accumulators,
                after_side,
                conditioning_values(
                    position,
                    after_side,
                    feature_version,
                ),
            )
    if undo is not None:
        context.pop()
        position.pop(undo)


def measure_inference_cost(
    move_kind: str,
    iterations: int = 50_000,
    repeats: int = 5,
    seed: int = 0,
    warmup_iterations: int = 2_000,
    feature_version: int = FEATURE_VERSION,
    relation_features: int = 0,
) -> InferenceCost:
    if move_kind not in ("quiet", "capture", "orientation_flip"):
        raise ValueError(
            "move kind must be quiet, capture, or orientation_flip"
        )
    if iterations < 1 or repeats < 1 or warmup_iterations < 0:
        raise ValueError("invalid iteration or repeat count")
    position, move, captured = _select_moves(move_kind)
    durations: List[float] = []
    for repeat_index in range(repeats):
        model = NNUEModel.random(
            seed + repeat_index,
            feature_version=feature_version,
            relation_features=relation_features,
        )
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
        feature_version,
        relation_features,
        iterations,
        repeats,
        statistics.median(durations),
        min(durations),
        max(durations),
    )


def _uniform_square_model(
    seed: int,
    feature_version: int,
    relation_features: int,
) -> NNUEModel:
    base = NNUEModel.random(
        seed,
        feature_version=feature_version,
        relation_features=relation_features,
    )
    weights = base.feature_weights.copy()
    block_rows = tuple(
        len(squares)
        for squares in COMPACT_SQUARES_BY_LOCAL_PIECE
    )
    row_counts = block_rows
    start = 0
    for row_count in row_counts:
        weights[start : start + row_count] = weights[start]
        start += row_count
    total_rows = feature_count_for_version(
        feature_version,
        relation_features,
    )
    if start > total_rows:
        raise AssertionError("uniform benchmark model row count mismatch")
    weights[start:total_rows] = 0.0
    return NNUEModel(
        weights,
        base.hidden1_weights,
        base.hidden1_bias,
        base.hidden2_weights,
        base.hidden2_bias,
        base.output_weights,
        base.output_bias,
        feature_version=feature_version,
        relation_features=relation_features,
    )


def _native_model_arguments(model: NNUEModel):
    buffers = tuple(
        np.ascontiguousarray(
            getattr(model, name),
            dtype=np.float32,
        ).reshape(-1)
        for name in PARAMETER_NAMES
    )
    return (
        model.feature_width,
        model.hidden1_width,
        model.hidden2_width,
    ) + buffers + (
        model.feature_version,
        model.relation_features,
    )


def measure_search_cost(
    depth: int = 4,
    repeats: int = 5,
    seed: int = 0,
    feature_version: int = FEATURE_VERSION,
    relation_features: int = 0,
) -> SearchCost:
    if depth < 1 or repeats < 1:
        raise ValueError("invalid search depth or repeat count")
    from . import _search_native

    model = _uniform_square_model(
        seed,
        feature_version,
        relation_features,
    )
    native_model = _native_model_arguments(model)
    warmup_started = time.perf_counter_ns()
    for _ in range(10):
        warmup_position = Position.from_fen(ORIENTATION_POSITION_FEN)
        _search_native.search_native(
            warmup_position,
            depth,
            nnue_model=native_model,
            profile_nnue=True,
        )
    warmup_elapsed = max(1, time.perf_counter_ns() - warmup_started)
    search_runs = max(
        2,
        min(2_000, (10_000_000_000 + warmup_elapsed - 1) // warmup_elapsed),
    )
    samples = []
    for _ in range(repeats):
        nodes = 0
        flips = 0
        refreshes = 0
        started = time.perf_counter_ns()
        for _ in range(search_runs):
            position = Position.from_fen(ORIENTATION_POSITION_FEN)
            raw = _search_native.search_native(
                position,
                depth,
                nnue_model=native_model,
                profile_nnue=True,
            )
            nodes += int(raw[3])
            flips += int(raw[6]["orientation_flips"])
            refreshes += int(raw[6]["accumulator_refreshes"])
        elapsed = time.perf_counter_ns() - started
        samples.append(
            (
                elapsed / max(1, nodes),
                nodes // search_runs,
                flips // search_runs,
                refreshes // search_runs,
            )
        )
    chosen = min(samples, key=lambda item: item[0])
    return SearchCost(
        feature_version,
        relation_features,
        depth,
        chosen[1],
        chosen[0],
        chosen[2],
        chosen[3],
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
    parser.add_argument("--search-depth", type=int, default=0)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    print(
        "features {} feature width {} (warm runs)".format(
            FEATURE_COUNT,
            FEATURE_WIDTH,
        )
    )
    costs = {}
    for relation_features in (
        0,
        RELATION_FEATURES_PER_PERSPECTIVE,
        RELATION_WITH_WEAK_FEATURES_PER_PERSPECTIVE,
    ):
        for kind in ("quiet", "capture", "orientation_flip"):
            cost = measure_inference_cost(
                kind,
                iterations=args.iterations,
                repeats=args.repeat,
                relation_features=relation_features,
            )
            costs[(relation_features, kind)] = cost
            per_second = 1_000_000_000 / cost.nanoseconds_per_node
            print(
                (
                    "relations {} {} move update plus score: "
                    "median {:.2f} us/node "
                    "(range {:.2f}-{:.2f}), {:.0f} nodes/s"
                ).format(
                    relation_features,
                    kind,
                    cost.nanoseconds_per_node / 1_000,
                    cost.minimum_nanoseconds / 1_000,
                    cost.maximum_nanoseconds / 1_000,
                    per_second,
                )
            )
    for kind in ("quiet", "capture", "orientation_flip"):
        base = costs[(0, kind)].nanoseconds_per_node
        for relation_features in (
            RELATION_FEATURES_PER_PERSPECTIVE,
            RELATION_WITH_WEAK_FEATURES_PER_PERSPECTIVE,
        ):
            relations = costs[
                (relation_features, kind)
            ].nanoseconds_per_node
            print(
                "{} relations {} overhead: {:+.1f}%".format(
                    kind,
                    relation_features,
                    (relations / base - 1.0) * 100.0,
                )
            )
    if args.search_depth:
        search_costs = {}
        for relation_features in (
            0,
            RELATION_FEATURES_PER_PERSPECTIVE,
            RELATION_WITH_WEAK_FEATURES_PER_PERSPECTIVE,
        ):
            search_cost = measure_search_cost(
                args.search_depth,
                repeats=args.repeat,
                relation_features=relation_features,
            )
            search_costs[relation_features] = search_cost
            print(
                (
                    "relations {} native search depth {}: "
                    "{:.2f} us/node, {} nodes, "
                    "{} orientation flips, {} refreshes"
                ).format(
                    relation_features,
                    search_cost.depth,
                    search_cost.nanoseconds_per_node / 1_000,
                    search_cost.nodes,
                    search_cost.orientation_flips,
                    search_cost.accumulator_refreshes,
                )
            )
        base = search_costs[0].nanoseconds_per_node
        for relation_features in (
            RELATION_FEATURES_PER_PERSPECTIVE,
            RELATION_WITH_WEAK_FEATURES_PER_PERSPECTIVE,
        ):
            relations = search_costs[
                relation_features
            ].nanoseconds_per_node
            print(
                "native search relations {} overhead: {:+.1f}%".format(
                    relation_features,
                    (relations / base - 1.0) * 100.0,
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
