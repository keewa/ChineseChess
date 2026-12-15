from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..layout import BLACK, RED
from ..training_data import TrainingSample
from .features import (
    FEATURE_COUNT,
    FEATURE_VERSION,
    PERSPECTIVES,
    active_features,
)
from .model import NNUEModel, load_model
from .training import evaluate_samples, load_split_datasets


def _frequency_summary(values: np.ndarray) -> dict:
    return {
        "minimum": int(values.min()),
        "maximum": int(values.max()),
        "mean": float(values.mean()),
        "percentiles": {
            "p10": float(np.percentile(values, 10)),
            "p25": float(np.percentile(values, 25)),
            "p50": float(np.percentile(values, 50)),
            "p75": float(np.percentile(values, 75)),
            "p90": float(np.percentile(values, 90)),
        },
        "buckets": {
            "zero": int(np.sum(values == 0)),
            "1_to_9": int(np.sum((values >= 1) & (values <= 9))),
            "10_to_99": int(np.sum((values >= 10) & (values <= 99))),
            "100_or_more": int(np.sum(values >= 100)),
        },
    }


def _perspective_counts(
    samples: Sequence[TrainingSample],
    perspective: int,
) -> np.ndarray:
    counts = np.zeros(FEATURE_COUNT, dtype=np.int64)
    for sample in samples:
        for feature_id in active_features(
            sample.position,
            perspective,
        ):
            counts[feature_id] += 1
    return counts


def _unseen_bucket(ratio: float) -> str:
    if ratio == 0.0:
        return "zero"
    if ratio <= 0.10:
        return "over_0_to_10_percent"
    if ratio <= 0.25:
        return "over_10_to_25_percent"
    return "over_25_percent"


def diagnose_feature_coverage(
    train_samples: Sequence[TrainingSample],
    validation_samples: Sequence[TrainingSample],
    model: Optional[NNUEModel] = None,
) -> dict:
    if not train_samples:
        raise ValueError("training split is empty")
    train_by_perspective = {
        "red": _perspective_counts(train_samples, RED),
        "black": _perspective_counts(train_samples, BLACK),
    }
    validation_by_perspective = {
        "red": _perspective_counts(validation_samples, RED),
        "black": _perspective_counts(validation_samples, BLACK),
    }
    train_counts = train_by_perspective["red"] + train_by_perspective["black"]
    validation_counts = (
        validation_by_perspective["red"]
        + validation_by_perspective["black"]
    )
    seen_by_training = train_counts > 0
    unseen_validation = validation_counts[~seen_by_training]
    total_validation_activations = int(validation_counts.sum())
    unseen_validation_activations = int(unseen_validation.sum())
    by_perspective = {}
    for name, perspective in (("red", RED), ("black", BLACK)):
        train_perspective = train_by_perspective[name]
        validation_perspective = validation_by_perspective[name]
        unseen = (train_perspective == 0) & (validation_perspective > 0)
        by_perspective[name] = {
            "train_activations": int(train_perspective.sum()),
            "validation_activations": int(validation_perspective.sum()),
            "unseen_validation_features": int(np.sum(unseen)),
            "unseen_validation_activations": int(
                validation_perspective[unseen].sum()
            ),
            "train_frequency": _frequency_summary(train_perspective),
        }

    cohorts: Dict[str, List[dict]] = {
        "zero": [],
        "over_0_to_10_percent": [],
        "over_10_to_25_percent": [],
        "over_25_percent": [],
    }
    for sample in validation_samples:
        feature_ids = [
            feature_id
            for perspective in PERSPECTIVES
            for feature_id in active_features(sample.position, perspective)
        ]
        unseen_count = sum(
            train_counts[feature_id] == 0 for feature_id in feature_ids
        )
        ratio = unseen_count / len(feature_ids) if feature_ids else 0.0
        metrics = (
            evaluate_samples(model, [sample])
            if model is not None
            else None
        )
        cohorts[_unseen_bucket(ratio)].append(
            {
                "unseen_count": unseen_count,
                "feature_count": len(feature_ids),
                "metrics": metrics,
            }
        )
    cohort_report = {}
    for bucket, entries in cohorts.items():
        report = {"samples": len(entries)}
        if model is not None and entries:
            for metric in ("total_loss", "outcome_loss", "score_mae_cp"):
                values = [
                    entry["metrics"][metric]
                    for entry in entries
                    if entry["metrics"][metric] is not None
                ]
                report[metric] = (
                    float(np.mean(values)) if values else None
                )
        cohort_report[bucket] = report

    return {
        "feature_version": FEATURE_VERSION,
        "feature_count": FEATURE_COUNT,
        "train_samples": len(train_samples),
        "validation_samples": len(validation_samples),
        "train_frequency": _frequency_summary(train_counts),
        "validation_unseen_features": int(np.sum(unseen_validation > 0)),
        "validation_unseen_feature_fraction": float(
            np.mean(unseen_validation > 0)
        ),
        "validation_unseen_activations": unseen_validation_activations,
        "validation_unseen_activation_fraction": (
            unseen_validation_activations / total_validation_activations
            if total_validation_activations
            else 0.0
        ),
        "by_perspective": by_perspective,
        "validation_loss_by_unseen_feature_share": cohort_report,
        "model_evaluated": model is not None,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Diagnose NNUE feature coverage",
    )
    parser.add_argument(
        "--data",
        type=Path,
        action="append",
        required=True,
    )
    parser.add_argument("--model", type=Path)
    return parser


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    splits = load_split_datasets(args.data)
    model = load_model(args.model) if args.model is not None else None
    report = diagnose_feature_coverage(
        splits.train,
        splits.validation,
        model,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
