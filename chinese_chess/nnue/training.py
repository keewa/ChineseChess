from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from ..layout import RED
from ..search import MATE_DISTANCE_THRESHOLD
from ..training_data import TrainingDataReader, TrainingSample
from .features import (
    PERSPECTIVES,
    active_features,
    full_accumulators,
)
from .model import FEATURE_WIDTH, PARAMETER_NAMES, NNUEModel, save_model

OUTCOME_SCALE_CP = 400.0
SCORE_SCALE_CP = 400.0
SCORE_CLIP_CP = 10_000
OUTCOME_LOSS_WEIGHT = 1.0
SCORE_LOSS_WEIGHT = 0.5
DEFAULT_EPOCHS = 20
DEFAULT_BATCH_SIZE = 32
DEFAULT_LEARNING_RATE = 0.001


class SplitSamples(NamedTuple):
    train: Tuple[TrainingSample, ...]
    validation: Tuple[TrainingSample, ...]
    test: Tuple[TrainingSample, ...]


def _zero_gradients(model: NNUEModel) -> Dict[str, np.ndarray]:
    return {
        name: np.zeros_like(getattr(model, name), dtype=np.float64)
        for name in PARAMETER_NAMES
    }


def load_split_datasets(paths: Sequence[Path]) -> SplitSamples:
    groups = {"train": [], "validation": [], "test": []}
    for path in paths:
        reader = TrainingDataReader(path)
        reader.verify_integrity()
        opening_splits = reader.metadata.get("opening_splits")
        if not isinstance(opening_splits, dict):
            raise ValueError(
                "training data must contain fixed opening_splits metadata"
            )
        for sample in reader:
            split = opening_splits.get(sample.opening_id)
            if split not in groups:
                raise ValueError(
                    "opening is missing from the split mapping: {}".format(
                        sample.opening_id
                    )
                )
            groups[split].append(sample)
    return SplitSamples(
        tuple(groups["train"]),
        tuple(groups["validation"]),
        tuple(groups["test"]),
    )


def _score_target(search_score: int) -> Optional[float]:
    if abs(search_score) >= MATE_DISTANCE_THRESHOLD:
        return None
    return float(
        max(-SCORE_CLIP_CP, min(SCORE_CLIP_CP, search_score))
    )


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        exponential = math.exp(-value)
        return 1.0 / (1.0 + exponential)
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def loss_and_output_gradient(
    score: float,
    outcome: int,
    search_score: int,
) -> Tuple[float, float]:
    loss = 0.0
    gradient = 0.0
    if outcome != 0:
        signed_margin = outcome * score / OUTCOME_SCALE_CP
        loss += OUTCOME_LOSS_WEIGHT * float(
            np.logaddexp(0.0, -signed_margin)
        )
        probability = _sigmoid(signed_margin)
        gradient += (
            OUTCOME_LOSS_WEIGHT
            * -outcome
            * (1.0 - probability)
            / OUTCOME_SCALE_CP
        )
    target = _score_target(search_score)
    if target is not None:
        difference = (score - target) / SCORE_SCALE_CP
        loss += 0.5 * SCORE_LOSS_WEIGHT * difference * difference
        gradient += (
            SCORE_LOSS_WEIGHT
            * difference
            / SCORE_SCALE_CP
        )
    return loss, gradient


def accumulate_sample_gradients(
    model: NNUEModel,
    sample: TrainingSample,
    gradients: Dict[str, np.ndarray],
) -> float:
    accumulators = full_accumulators(
        model.feature_weights,
        sample.position,
    )
    forward = model.forward(accumulators, sample.position.side)
    loss, output_gradient = loss_and_output_gradient(
        forward.score,
        sample.outcome,
        sample.search_score,
    )

    gradients["output_bias"][0] += output_gradient
    gradients["output_weights"] += (
        forward.hidden2[:, None] * output_gradient
    )
    hidden2_gradient = (
        output_gradient
        * model.output_weights[:, 0]
        * (forward.hidden2 > 0.0)
    )
    gradients["hidden2_bias"] += hidden2_gradient
    gradients["hidden2_weights"] += np.outer(
        forward.hidden1,
        hidden2_gradient,
    )
    hidden1_gradient = (
        (hidden2_gradient @ model.hidden2_weights.T)
        * (forward.hidden1 > 0.0)
    )
    gradients["hidden1_bias"] += hidden1_gradient
    gradients["hidden1_weights"] += np.outer(
        forward.inputs,
        hidden1_gradient,
    )
    input_gradient = hidden1_gradient @ model.hidden1_weights.T
    if sample.position.side == RED:
        perspective_gradients = (
            input_gradient[:FEATURE_WIDTH],
            input_gradient[FEATURE_WIDTH:],
        )
    else:
        perspective_gradients = (
            input_gradient[FEATURE_WIDTH:],
            input_gradient[:FEATURE_WIDTH],
        )
    feature_gradients = gradients["feature_weights"]
    for perspective in PERSPECTIVES:
        gradient = perspective_gradients[perspective]
        for feature_id in active_features(
            sample.position,
            perspective,
        ):
            feature_gradients[feature_id] += gradient
    return loss


class AdamOptimizer:
    def __init__(
        self,
        model: NNUEModel,
        learning_rate: float = DEFAULT_LEARNING_RATE,
    ) -> None:
        self.learning_rate = learning_rate
        self.step_number = 0
        self.first_moment = {
            name: np.zeros_like(getattr(model, name), dtype=np.float64)
            for name in PARAMETER_NAMES
        }
        self.second_moment = {
            name: np.zeros_like(getattr(model, name), dtype=np.float64)
            for name in PARAMETER_NAMES
        }

    def step(
        self,
        model: NNUEModel,
        gradients: Dict[str, np.ndarray],
    ) -> None:
        self.step_number += 1
        beta1 = 0.9
        beta2 = 0.999
        correction1 = 1.0 - beta1**self.step_number
        correction2 = 1.0 - beta2**self.step_number
        for name in PARAMETER_NAMES:
            parameter = getattr(model, name)
            if not parameter.flags.writeable:
                raise ValueError("training model parameters must be writeable")
            gradient = gradients[name]
            first = self.first_moment[name]
            second = self.second_moment[name]
            first *= beta1
            first += (1.0 - beta1) * gradient
            second *= beta2
            second += (1.0 - beta2) * gradient * gradient
            first_unbiased = first / correction1
            second_unbiased = second / correction2
            update = (
                self.learning_rate
                * first_unbiased
                / (np.sqrt(second_unbiased) + 1e-8)
            )
            parameter[...] = (
                parameter.astype(np.float64) - update
            ).astype(np.float32)


def evaluate_samples(
    model: NNUEModel,
    samples: Sequence[TrainingSample],
) -> dict:
    total_loss = 0.0
    outcome_loss = 0.0
    score_loss = 0.0
    outcome_correct = 0
    outcome_count = 0
    score_error = 0.0
    score_count = 0
    for sample in samples:
        accumulators = full_accumulators(
            model.feature_weights,
            sample.position,
        )
        score = model.score(accumulators, sample.position.side)
        loss, _ = loss_and_output_gradient(
            score,
            sample.outcome,
            sample.search_score,
        )
        total_loss += loss
        if sample.outcome != 0:
            outcome_count += 1
            signed = sample.outcome * score / OUTCOME_SCALE_CP
            outcome_loss += OUTCOME_LOSS_WEIGHT * float(
                np.logaddexp(0.0, -signed)
            )
            if (score > 0.0) == (sample.outcome > 0):
                outcome_correct += 1
        target = _score_target(sample.search_score)
        if target is not None:
            difference = (score - target) / SCORE_SCALE_CP
            score_loss += (
                0.5 * SCORE_LOSS_WEIGHT * difference * difference
            )
            score_error += abs(score - target)
            score_count += 1
    count = len(samples)
    return {
        "samples": count,
        "total_loss": total_loss / count if count else None,
        "outcome_loss": (
            outcome_loss / outcome_count if outcome_count else None
        ),
        "outcome_accuracy": (
            outcome_correct / outcome_count if outcome_count else None
        ),
        "score_loss": score_loss / score_count if score_count else None,
        "score_mae_cp": (
            score_error / score_count if score_count else None
        ),
    }


def train_model(
    model: NNUEModel,
    train_samples: Sequence[TrainingSample],
    validation_samples: Sequence[TrainingSample] = (),
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    seed: int = 0,
) -> List[dict]:
    if not train_samples:
        raise ValueError("training split is empty")
    if epochs < 1 or batch_size < 1 or learning_rate <= 0.0:
        raise ValueError("invalid training parameters")
    random = np.random.default_rng(seed)
    optimizer = AdamOptimizer(model, learning_rate)
    history = []
    for epoch in range(1, epochs + 1):
        order = random.permutation(len(train_samples))
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            batch_indices = order[start : start + batch_size]
            gradients = _zero_gradients(model)
            batch_loss = 0.0
            for index in batch_indices:
                batch_loss += accumulate_sample_gradients(
                    model,
                    train_samples[int(index)],
                    gradients,
                )
            for gradient in gradients.values():
                gradient /= len(batch_indices)
            optimizer.step(model, gradients)
            total_loss += batch_loss
        record = {
            "epoch": epoch,
            "train_loss": total_loss / len(order),
            "validation": evaluate_samples(
                model,
                validation_samples,
            ),
        }
        history.append(record)
    return history


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be positive and finite")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a small NNUE model")
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=_positive_int, default=DEFAULT_EPOCHS)
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=DEFAULT_BATCH_SIZE,
    )
    parser.add_argument(
        "--learning-rate",
        type=_positive_float,
        default=DEFAULT_LEARNING_RATE,
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        splits = load_split_datasets(args.data)
        model = NNUEModel.random(args.seed)
        history = train_model(
            model,
            splits.train,
            splits.validation,
            args.epochs,
            args.batch_size,
            args.learning_rate,
            args.seed,
        )
        final_model = NNUEModel(**model.parameters())
        save_model(args.output, final_model)
    except (OSError, RuntimeError, ValueError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "train_samples": len(splits.train),
                "validation_samples": len(splits.validation),
                "test_samples_not_used": len(splits.test),
                "epochs": history,
                "output": str(args.output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
