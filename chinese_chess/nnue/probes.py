from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from chinese_chess.core.evaluation import BASELINE_EVALUATOR, evaluate_for_side
from chinese_chess.core.position import Position
from ..search import MATE_DISTANCE_THRESHOLD, search
from chinese_chess.training.training_data import TrainingDataReader, TrainingSample
from .features import conditioning_values, full_accumulators
from .model import NNUEModel, load_model, save_model
from .training import (
    SCORE_SCALE_CP,
    TrainingSession,
    _zero_gradients,
    accumulate_sample_gradients,
)


class RankingMetrics(NamedTuple):
    samples: int
    spearman: Optional[float]
    kendall_tau_b: Optional[float]
    sign_agreement: Optional[float]
    mean_error_cp: float
    mae_cp: float


def average_ranks(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    order = np.argsort(array, kind="mergesort")
    ordered = array[order]
    ranks = np.empty(len(array), dtype=np.float64)
    start = 0
    while start < len(array):
        end = start + 1
        while end < len(array) and ordered[end] == ordered[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + 1 + end)
        start = end
    return ranks


def spearman_rank_correlation(
    reference: Sequence[float],
    prediction: Sequence[float],
) -> Optional[float]:
    left = average_ranks(reference)
    right = average_ranks(prediction)
    if len(left) < 2 or np.all(left == left[0]) or np.all(right == right[0]):
        return None
    return float(np.corrcoef(left, right)[0, 1])


def kendall_tau_b(
    reference: Sequence[float],
    prediction: Sequence[float],
) -> Optional[float]:
    left = np.asarray(reference, dtype=np.float64)
    right = np.asarray(prediction, dtype=np.float64)
    count = len(left)
    if count < 2:
        return None
    upper = np.triu(np.ones((count, count), dtype=bool), k=1)
    left_sign = np.sign(left[None, :] - left[:, None]).astype(np.int8)
    right_sign = np.sign(right[None, :] - right[:, None]).astype(np.int8)
    concordant = int(
        np.count_nonzero(
            (left_sign != 0)
            & (right_sign != 0)
            & (left_sign == right_sign)
            & upper
        )
    )
    discordant = int(
        np.count_nonzero(
            (left_sign * right_sign < 0)
            & upper
        )
    )
    ties_left = int(
        np.count_nonzero((left_sign == 0) & upper)
    )
    ties_right = int(
        np.count_nonzero((right_sign == 0) & upper)
    )
    total_pairs = count * (count - 1) // 2
    denominator = math.sqrt(
        (total_pairs - ties_left) * (total_pairs - ties_right)
    )
    if denominator == 0.0:
        return None
    return float((concordant - discordant) / denominator)


def ranking_metrics(
    reference: Sequence[float],
    prediction: Sequence[float],
) -> RankingMetrics:
    expected = np.asarray(reference, dtype=np.float64)
    actual = np.asarray(prediction, dtype=np.float64)
    if len(expected) != len(actual):
        raise ValueError("reference and prediction lengths do not match")
    signed = expected[expected != 0.0]
    predicted_signed = actual[expected != 0.0]
    agreement = (
        float(np.mean(np.sign(signed) == np.sign(predicted_signed)))
        if len(signed)
        else None
    )
    difference = actual - expected
    return RankingMetrics(
        len(expected),
        spearman_rank_correlation(expected, actual),
        kendall_tau_b(expected, actual),
        agreement,
        float(np.mean(difference)) if len(difference) else 0.0,
        float(np.mean(np.abs(difference))) if len(difference) else 0.0,
    )


def _metrics_dict(metrics: RankingMetrics) -> dict:
    return metrics._asdict()


def _predict_model(
    model: NNUEModel,
    samples: Sequence[TrainingSample],
) -> List[float]:
    values = []
    for sample in samples:
        accumulators = full_accumulators(
            model.feature_weights,
            sample.position,
            model.feature_version,
        )
        values.append(
            float(
                model.score(
                    accumulators,
                    sample.position.side,
                    conditioning_values(
                        sample.position,
                        sample.position.side,
                        model.feature_version,
                    ),
                )
            )
        )
    return values


def _depth_scores(arguments: Tuple[int, str, int]) -> Tuple[int, int, int]:
    index, fen, depth = arguments
    result = search(Position.from_fen(fen), depth)
    return index, int(result.score), int(result.nodes)


def _write_json(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _sample_occurrences(
    path: Path,
    count: int,
    seed: int,
    require_score_label: bool,
) -> Tuple[int, int, Tuple[TrainingSample, ...]]:
    reader = TrainingDataReader(path)
    reader.verify_integrity()
    candidates: List[TrainingSample] = []
    total = 0
    for sample in reader:
        total += 1
        if require_score_label and abs(sample.search_score) >= MATE_DISTANCE_THRESHOLD:
            continue
        candidates.append(sample)
    if count > len(candidates):
        raise ValueError(
            "cannot sample {} occurrences from {}".format(
                count,
                len(candidates),
            )
        )
    random = np.random.default_rng(seed)
    indices = np.sort(
        random.choice(len(candidates), count, replace=False)
    )
    selected = tuple(candidates[int(index)] for index in indices)
    return total, len(candidates), selected


def _parse_model(specification: str) -> Tuple[str, Path]:
    name, separator, path = specification.partition("=")
    if not separator or not name or not path:
        raise ValueError("model must use name=path")
    return name, Path(path)


def _run_ranking(args) -> int:
    started = time.time()
    total, eligible, samples = _sample_occurrences(
        args.validation_data,
        args.samples,
        args.seed,
        require_score_label=False,
    )
    models = [
        (name, load_model(path))
        for name, path in (_parse_model(item) for item in args.model)
    ]
    predictions: Dict[str, List[float]] = {
        "traditional": [
            float(evaluate_for_side(sample.position))
            for sample in samples
        ]
    }
    fingerprints: Dict[str, str] = {
        "traditional": BASELINE_EVALUATOR.identifier
    }
    for name, model in models:
        predictions[name] = _predict_model(model, samples)
        fingerprints[name] = model.fingerprint
    reference_source = None
    if args.reference_report is not None:
        previous = json.loads(
            args.reference_report.read_text(encoding="utf-8")
        )
        positions = previous.get("positions")
        if (
            previous.get("kind") != "depth-ranking-probe"
            or not isinstance(positions, list)
            or len(positions) != len(samples)
            or int(previous.get("reference", {}).get("depth", -1))
            != args.depth
            or any(
                item.get("fen") != sample.position.fen()
                for item, sample in zip(positions, samples)
            )
        ):
            raise ValueError(
                "reference report does not match selected positions and depth"
            )
        scores = [int(item["reference_score"]) for item in positions]
        nodes = [int(item.get("reference_nodes", 0)) for item in positions]
        reference_source = str(args.reference_report)
    else:
        tasks = [
            (index, sample.position.fen(), args.depth)
            for index, sample in enumerate(samples)
        ]
        scores = [0] * len(samples)
        nodes = [0] * len(samples)
        errors = []
        completed = 0
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(_depth_scores, task) for task in tasks]
            for future in as_completed(futures):
                try:
                    index, score, node_count = future.result()
                except Exception as exc:
                    errors.append(repr(exc))
                else:
                    scores[index] = score
                    nodes[index] = node_count
                completed += 1
                if completed % 100 == 0 or completed == len(tasks):
                    print(
                        "depth progress {}/{} errors={}".format(
                            completed,
                            len(tasks),
                            len(errors),
                        ),
                        flush=True,
                    )
        if errors:
            raise RuntimeError(
                "depth reference failures: {}".format(errors[:3])
            )
    reference = np.asarray(scores, dtype=np.float64)
    nonmate = np.abs(reference) < MATE_DISTANCE_THRESHOLD
    report = {
        "kind": "depth-ranking-probe",
        "data": {
            "path": str(args.validation_data),
            "total_occurrences": total,
            "eligible_occurrences": eligible,
            "sampled_occurrences": len(samples),
            "unique_input_positions": len({
                (tuple(sample.position.pieces), sample.position.side)
                for sample in samples
            }),
            "seed": args.seed,
        },
        "reference": {
            "depth": args.depth,
            "evaluator": "traditional static",
            "rule_context": "fresh standalone position; no prior game history",
            "mate_threshold": MATE_DISTANCE_THRESHOLD,
            "mate_references": int(np.sum(~nonmate)),
            "total_nodes": int(sum(nodes)),
            "reused_from": reference_source,
        },
        "predictors": fingerprints,
        "metrics": {
            name: {
                "nonmate_reference": _metrics_dict(
                    ranking_metrics(
                        reference[nonmate],
                        np.asarray(values, dtype=np.float64)[nonmate],
                    )
                ),
                "all_references": _metrics_dict(
                    ranking_metrics(reference, values)
                ),
            }
            for name, values in predictions.items()
        },
        "elapsed_seconds": time.time() - started,
        "positions": [
            {
                "sample": index,
                "fen": sample.position.fen(),
                "opening_id": sample.opening_id,
                "game_id": sample.game_id,
                "sequence_index": sample.sequence_index,
                "stored_search_score": sample.search_score,
                "reference_score": scores[index],
                "reference_nodes": nodes[index],
                "predictions": {
                    name: values[index]
                    for name, values in predictions.items()
                },
            }
            for index, sample in enumerate(samples)
        ],
    }
    _write_json(args.output, report)
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    return 0


def _regression_metrics(
    model: NNUEModel,
    samples: Sequence[TrainingSample],
) -> dict:
    predicted = _predict_model(model, samples)
    target = [float(sample.search_score) for sample in samples]
    difference = np.asarray(predicted) - np.asarray(target)
    return {
        "samples": len(samples),
        "mae_cp": float(np.mean(np.abs(difference))),
        "rmse_cp": float(np.sqrt(np.mean(difference * difference))),
        "max_abs_error_cp": float(np.max(np.abs(difference))),
        "mean_error_cp": float(np.mean(difference)),
    }


def _input_conflict_floor(samples: Sequence[TrainingSample]) -> dict:
    groups: Dict[Tuple[Tuple[int, ...], int], List[int]] = {}
    for sample in samples:
        key = tuple(sample.position.pieces), sample.position.side
        groups.setdefault(key, []).append(sample.search_score)
    conflicts = sum(
        len(set(values)) > 1
        for values in groups.values()
    )
    errors = []
    for values in groups.values():
        median = float(np.median(values))
        errors.extend(abs(value - median) for value in values)
    return {
        "unique_inputs": len(groups),
        "conflicting_inputs": conflicts,
        "lower_bound_mae_cp": (
            float(np.mean(errors)) if errors else 0.0
        ),
    }


def _run_overfit(args) -> int:
    started = time.time()
    total, eligible, samples = _sample_occurrences(
        args.data,
        args.samples,
        args.seed,
        require_score_label=True,
    )
    if args.initial_model is not None:
        initial = load_model(args.initial_model)
        if (
            initial.feature_width != args.feature_width
            or initial.hidden1_width != args.hidden1_width
            or initial.hidden2_width != args.hidden2_width
        ):
            raise ValueError(
                "initial model widths do not match"
            )
        model = NNUEModel(
            **{
                name: np.array(value, dtype=np.float32, copy=True)
                for name, value in initial.parameters().items()
            },
            feature_version=initial.feature_version,
            relation_features=initial.relation_features,
        )
        initial_fingerprint = initial.fingerprint
    else:
        model = NNUEModel.random(
            args.model_seed,
            args.hidden1_width,
            args.hidden2_width,
            args.feature_width,
        )
        initial_fingerprint = NNUEModel(
            **model.parameters(),
            feature_version=model.feature_version,
            relation_features=model.relation_features,
        ).fingerprint
    session = TrainingSession.new(
        model,
        args.learning_rate,
        args.training_seed,
        outcome_loss_weight=0.0,
    )
    history = []
    for epoch in range(1, args.epochs + 1):
        order = session.random.permutation(len(samples))
        for start in range(0, len(order), args.batch_size):
            batch_indices = order[start : start + args.batch_size]
            gradients = _zero_gradients(session.model)
            for index in batch_indices:
                accumulate_sample_gradients(
                    session.model,
                    samples[int(index)],
                    gradients,
                    outcome_loss_weight=0.0,
                )
            for gradient in gradients.values():
                gradient /= len(batch_indices)
            session.optimizer.step(session.model, gradients)
        session.completed_epoch = epoch
        if (
            epoch == 1
            or epoch % args.evaluate_every == 0
            or epoch == args.epochs
        ):
            metrics = _regression_metrics(session.model, samples)
            record = {
                "epoch": epoch,
                "optimizer_step": session.optimizer.step_number,
                **metrics,
            }
            history.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
    final_metrics = _regression_metrics(session.model, samples)
    report = {
        "kind": "overfit-capacity-probe",
        "data": {
            "path": str(args.data),
            "total_occurrences": total,
            "score_labeled_occurrences": eligible,
            "sampled_occurrences": len(samples),
            "seed": args.seed,
            "label_conflicts": _input_conflict_floor(samples),
            "search_score_min": min(sample.search_score for sample in samples),
            "search_score_max": max(sample.search_score for sample in samples),
            "search_score_std_cp": float(np.std([
                sample.search_score for sample in samples
            ], ddof=1)),
        },
        "model": {
            "feature_width": args.feature_width,
            "hidden1_width": args.hidden1_width,
            "hidden2_width": args.hidden2_width,
            "parameters": int(sum(
                value.size for value in session.model.parameters().values()
            )),
            "fingerprint": NNUEModel(
                **session.model.parameters(),
                feature_version=session.model.feature_version,
                relation_features=session.model.relation_features,
            ).fingerprint,
            "initial_fingerprint": initial_fingerprint,
        },
        "objective": {
            "score_scale_cp": SCORE_SCALE_CP,
            "outcome_loss_weight": 0.0,
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "training_seed": args.training_seed,
        },
        "history": history,
        "final": final_metrics,
        "elapsed_seconds": time.time() - started,
    }
    save_model(args.output, session.model)
    _write_json(args.report, report)
    print(json.dumps({
        "final": final_metrics,
        "output": str(args.output),
        "report": str(args.report),
    }, ensure_ascii=False, indent=2))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="NNUE fitting and depth-ranking probes"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    overfit = commands.add_parser("overfit")
    overfit.add_argument("--data", type=Path, required=True)
    overfit.add_argument("--samples", type=int, default=1000)
    overfit.add_argument("--seed", type=int, default=20261217)
    overfit.add_argument("--epochs", type=int, default=1000)
    overfit.add_argument("--batch-size", type=int, default=32)
    overfit.add_argument("--learning-rate", type=float, default=0.001)
    overfit.add_argument("--training-seed", type=int, default=2026)
    overfit.add_argument("--model-seed", type=int, default=2026)
    overfit.add_argument("--hidden1-width", type=int, default=16)
    overfit.add_argument("--hidden2-width", type=int, default=32)
    overfit.add_argument("--feature-width", type=int, default=128)
    overfit.add_argument("--initial-model", type=Path)
    overfit.add_argument("--evaluate-every", type=int, default=25)
    overfit.add_argument("--output", type=Path, required=True)
    overfit.add_argument("--report", type=Path, required=True)
    overfit.set_defaults(handler=_run_overfit)

    ranking = commands.add_parser("ranking")
    ranking.add_argument("--validation-data", type=Path, required=True)
    ranking.add_argument("--samples", type=int, default=2000)
    ranking.add_argument("--seed", type=int, default=20261217)
    ranking.add_argument("--depth", type=int, default=6)
    ranking.add_argument("--workers", type=int, default=140)
    ranking.add_argument("--reference-report", type=Path)
    ranking.add_argument(
        "--model",
        action="append",
        default=[],
        help="model to compare, as name=path",
    )
    ranking.add_argument("--output", type=Path, required=True)
    ranking.set_defaults(handler=_run_ranking)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
