from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from ..layout import BLACK, RED
from ..openings import load_openings
from ..training_data import TrainingSample
from .features import (
    FEATURE_VERSION,
    PERSPECTIVES,
    active_features,
    feature_block_count_for_version,
    feature_count_for_version,
    feature_layout_for_version,
    feature_bucket,
    features_per_feature_block_for_version,
    features_per_perspective_for_version,
)
from .model import NNUEModel, load_model
from .training import evaluate_samples, load_training_datasets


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
    feature_version: int = FEATURE_VERSION,
) -> np.ndarray:
    counts = np.zeros(
        feature_count_for_version(feature_version),
        dtype=np.int64,
    )
    for sample in samples:
        for feature_id in active_features(
            sample.position,
            perspective,
            feature_version,
        ):
            counts[feature_id] += 1
    return counts


def _bucket_sample_counts(
    samples: Sequence[TrainingSample],
    perspective: int,
    feature_version: int,
) -> List[int]:
    counts = [0] * feature_block_count_for_version(feature_version)
    for sample in samples:
        counts[
            feature_bucket(
                sample.position,
                perspective,
                feature_version,
            )
        ] += 1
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
    opening_families: Optional[Mapping[str, str]] = None,
) -> dict:
    if not train_samples:
        raise ValueError("training split is empty")
    feature_version = (
        model.feature_version
        if model is not None
        else FEATURE_VERSION
    )
    train_by_perspective = {
        "red": _perspective_counts(
            train_samples,
            RED,
            feature_version,
        ),
        "black": _perspective_counts(
            train_samples,
            BLACK,
            feature_version,
        ),
    }
    validation_by_perspective = {
        "red": _perspective_counts(
            validation_samples,
            RED,
            feature_version,
        ),
        "black": _perspective_counts(
            validation_samples,
            BLACK,
            feature_version,
        ),
    }
    train_counts = train_by_perspective["red"] + train_by_perspective["black"]
    validation_counts = (
        validation_by_perspective["red"]
        + validation_by_perspective["black"]
    )
    seen_by_training = train_counts > 0
    unseen_validation = validation_counts[~seen_by_training]
    rows_per_block = features_per_feature_block_for_version(
        feature_version
    )
    block_count = feature_block_count_for_version(feature_version)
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
            "train_samples_by_bucket": _bucket_sample_counts(
                train_samples,
                perspective,
                feature_version,
            ),
            "validation_samples_by_bucket": _bucket_sample_counts(
                validation_samples,
                perspective,
                feature_version,
            ),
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
    actual_train_families = (
        {
            opening_families.get(
                sample.opening_id,
                "unmapped",
            )
            for sample in train_samples
        }
        if opening_families is not None
        else set()
    )
    family_stats = defaultdict(
        lambda: {
            "samples": 0,
            "activations": 0,
            "unseen_activations": 0,
            "unseen_features": set(),
        }
    )
    for sample in validation_samples:
        feature_ids = [
            feature_id
            for perspective in PERSPECTIVES
            for feature_id in active_features(
                sample.position,
                perspective,
                feature_version,
            )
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
        if opening_families is not None:
            family = opening_families.get(
                sample.opening_id,
                "unmapped",
            )
            stats = family_stats[family]
            stats["samples"] += 1
            stats["activations"] += len(feature_ids)
            stats["unseen_activations"] += unseen_count
            stats["unseen_features"].update(
                feature_id
                for feature_id in feature_ids
                if train_counts[feature_id] == 0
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

    family_report = None
    if opening_families is not None:
        by_family = {}
        absent_activations = 0
        present_activations = 0
        for family, stats in sorted(family_stats.items()):
            present = family in actual_train_families
            if present:
                present_activations += stats["unseen_activations"]
            else:
                absent_activations += stats["unseen_activations"]
            by_family[family] = {
                "samples": stats["samples"],
                "activations": stats["activations"],
                "unseen_activations": stats["unseen_activations"],
                "unseen_activation_fraction": (
                    stats["unseen_activations"] / stats["activations"]
                    if stats["activations"]
                    else 0.0
                ),
                "unseen_features": len(stats["unseen_features"]),
                "actual_train_family": present,
            }
        family_report = {
            "actual_train_families": sorted(actual_train_families),
            "validation_families": by_family,
            "unseen_activations_from_actual_train_families": (
                present_activations
            ),
            "unseen_activations_from_absent_train_families": (
                absent_activations
            ),
        }

    return {
        "feature_version": feature_version,
        "feature_count": feature_count_for_version(feature_version),
        "features_per_perspective": features_per_perspective_for_version(
            feature_version
        ),
        "feature_blocks": block_count,
        "features_per_block": rows_per_block,
        "feature_layout": feature_layout_for_version(feature_version),
        "train_samples": len(train_samples),
        "validation_samples": len(validation_samples),
        "train_frequency": _frequency_summary(train_counts),
        "train_frequency_by_block": [
            _frequency_summary(
                train_counts[
                    block * rows_per_block : (block + 1) * rows_per_block
                ]
            )
            for block in range(block_count)
        ],
        "validation_unseen_features_by_block": [
            int(
                np.sum(
                    (
                        train_counts[
                            block * rows_per_block :
                            (block + 1) * rows_per_block
                        ]
                        == 0
                    )
                    & (
                        validation_counts[
                            block * rows_per_block :
                            (block + 1) * rows_per_block
                        ]
                        > 0
                    )
                )
            )
            for block in range(block_count)
        ],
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
        "validation_by_family": family_report,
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
    parser.add_argument(
        "--validation-data",
        type=Path,
        action="append",
        required=True,
    )
    parser.add_argument("--model", type=Path)
    parser.add_argument(
        "--openings-file",
        type=Path,
        help="opening file/directory used to map samples to families",
    )
    return parser


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    datasets = load_training_datasets(
        args.data,
        args.validation_data,
    )
    model = load_model(args.model) if args.model is not None else None
    opening_families = None
    if args.openings_file is not None:
        opening_families = {
            opening.name: opening.family or "unclassified"
            for opening in load_openings(args.openings_file)
        }
    report = diagnose_feature_coverage(
        datasets.train,
        datasets.validation,
        model,
        opening_families,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
