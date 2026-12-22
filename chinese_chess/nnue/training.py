from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from ..layout import RED
from ..search import MATE_DISTANCE_THRESHOLD
from ..shard_data import (
    is_shard_catalog,
    load_shard_catalog,
)
from ..training_data import (
    DATASET_ROLES,
    TrainingDataReader,
    TrainingSample,
    sha256_file,
)
from .features import (
    BUCKET_FEATURE_VERSION,
    COMPACT_CONDITIONED_FEATURE_VERSION,
    COMPACT_FEATURE_VERSION,
    MIRROR_FEATURE_VERSION,
    PERSPECTIVES,
    ROOK_BUCKET_FEATURE_VERSION,
    SUPPORTED_FEATURE_VERSIONS,
    active_features,
    compact_feature_weights,
    conditioning_values,
    full_accumulators,
)
from .model import (
    FEATURE_VERSION,
    MODEL_FORMAT_VERSION,
    PARAMETER_NAMES,
    NNUEModel,
    conditioning_count_for_version,
    load_model,
    save_model,
)

OUTCOME_SCALE_CP = 400.0
SCORE_SCALE_CP = 400.0
SCORE_CLIP_CP = 10_000
OUTCOME_LOSS_WEIGHT = 1.0
DRAW_LOSS_WEIGHT = 0.0
SCORE_LOSS_WEIGHT = 0.5
DEFAULT_EPOCHS = 20
DEFAULT_BATCH_SIZE = 32
DEFAULT_LEARNING_RATE = 0.001
CHECKPOINT_VERSION = 2


class TrainingDatasets(NamedTuple):
    train: Tuple[TrainingSample, ...]
    validation: Tuple[TrainingSample, ...]


class DatasetFingerprint(NamedTuple):
    sha256: str
    bytes: int
    records: int


def initialize_conditioning_from_flat_model(
    model: NNUEModel,
) -> NNUEModel:
    if model.feature_version == MIRROR_FEATURE_VERSION:
        target_version = BUCKET_FEATURE_VERSION
    elif model.feature_version == COMPACT_FEATURE_VERSION:
        target_version = COMPACT_CONDITIONED_FEATURE_VERSION
    else:
        raise ValueError(
            "conditioning initialization requires a mirrored flat model"
        )
    parameters = {
        name: np.array(value, dtype=np.float32, copy=True)
        for name, value in model.parameters().items()
    }
    context_count = conditioning_count_for_version(target_version)
    parameters["hidden1_weights"] = np.concatenate(
        (
            parameters["hidden1_weights"],
            np.zeros(
                (context_count, model.hidden1_width),
                dtype=np.float32,
            ),
        ),
        axis=0,
    )
    return NNUEModel(
        **parameters,
        feature_version=target_version,
    )


def initialize_compact_from_full_model(
    model: NNUEModel,
) -> NNUEModel:
    target_versions = {
        MIRROR_FEATURE_VERSION: COMPACT_FEATURE_VERSION,
        BUCKET_FEATURE_VERSION: COMPACT_CONDITIONED_FEATURE_VERSION,
    }
    target_version = target_versions.get(model.feature_version)
    if target_version is None:
        raise ValueError(
            "compact initialization requires a mirrored full-table model"
        )
    parameters = {
        name: np.array(value, dtype=np.float32, copy=True)
        for name, value in model.parameters().items()
    }
    parameters["feature_weights"] = compact_feature_weights(
        model.feature_weights
    )
    return NNUEModel(
        **parameters,
        feature_version=target_version,
    )


def initialize_rook_buckets_from_compact_model(
    model: NNUEModel,
) -> NNUEModel:
    if model.feature_version != COMPACT_FEATURE_VERSION:
        raise ValueError(
            "rook bucket initialization requires a compact model"
        )
    parameters = {
        name: np.array(value, dtype=np.float32, copy=True)
        for name, value in model.parameters().items()
    }
    parameters["feature_weights"] = np.concatenate(
        (
            model.feature_weights,
            model.feature_weights,
        ),
        axis=0,
    )
    return NNUEModel(
        **parameters,
        feature_version=ROOK_BUCKET_FEATURE_VERSION,
    )


def _zero_gradients(model: NNUEModel) -> Dict[str, np.ndarray]:
    return {
        name: np.zeros_like(getattr(model, name), dtype=np.float64)
        for name in PARAMETER_NAMES
    }


def _load_role_datasets(
    paths: Sequence[Path],
    expected_role: str,
) -> Tuple[TrainingSample, ...]:
    if not paths:
        raise ValueError(
            "{} data requires at least one file".format(expected_role)
        )
    samples: List[TrainingSample] = []
    for path in paths:
        if is_shard_catalog(path):
            metadata, contents = load_shard_catalog(path)
        else:
            reader = TrainingDataReader(path)
            reader.verify_integrity()
            metadata = reader.metadata
            contents = tuple(reader)
        role = metadata.get("dataset_role")
        if role not in DATASET_ROLES:
            raise ValueError(
                "training data requires dataset_role train or validation"
            )
        if role != expected_role:
            raise ValueError(
                "expected {} data, got {} data".format(
                    expected_role,
                    role,
                )
            )
        samples.extend(contents)
    return tuple(samples)


def load_training_datasets(
    train_paths: Sequence[Path],
    validation_paths: Sequence[Path],
) -> TrainingDatasets:
    return TrainingDatasets(
        _load_role_datasets(train_paths, "train"),
        _load_role_datasets(validation_paths, "validation"),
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
    outcome_loss_weight: float = OUTCOME_LOSS_WEIGHT,
    draw_loss_weight: float = DRAW_LOSS_WEIGHT,
    outcome_labeled: bool = True,
    score_loss_weight: float = SCORE_LOSS_WEIGHT,
) -> Tuple[float, float]:
    loss = 0.0
    gradient = 0.0
    if outcome_labeled and outcome != 0 and outcome_loss_weight > 0.0:
        signed_margin = outcome * score / OUTCOME_SCALE_CP
        loss += outcome_loss_weight * float(
            np.logaddexp(0.0, -signed_margin)
        )
        probability = _sigmoid(signed_margin)
        gradient += (
            outcome_loss_weight
            * -outcome
            * (1.0 - probability)
            / OUTCOME_SCALE_CP
        )
    elif outcome_labeled and outcome == 0 and draw_loss_weight > 0.0:
        margin = score / OUTCOME_SCALE_CP
        loss += draw_loss_weight * 0.5 * float(
            np.logaddexp(0.0, -margin)
            + np.logaddexp(0.0, margin)
        )
        probability = _sigmoid(margin)
        gradient += (
            draw_loss_weight
            * (probability - 0.5)
            / OUTCOME_SCALE_CP
        )
    target = _score_target(search_score)
    if target is not None and score_loss_weight > 0.0:
        difference = (score - target) / SCORE_SCALE_CP
        loss += 0.5 * score_loss_weight * difference * difference
        gradient += (
            score_loss_weight
            * difference
            / SCORE_SCALE_CP
        )
    return loss, gradient


def accumulate_sample_gradients(
    model: NNUEModel,
    sample: TrainingSample,
    gradients: Dict[str, np.ndarray],
    outcome_loss_weight: float = OUTCOME_LOSS_WEIGHT,
    draw_loss_weight: float = DRAW_LOSS_WEIGHT,
    score_loss_weight: float = SCORE_LOSS_WEIGHT,
) -> float:
    accumulators = full_accumulators(
        model.feature_weights,
        sample.position,
        model.feature_version,
    )
    forward = model.forward(
        accumulators,
        sample.position.side,
        conditioning_values(
            sample.position,
            sample.position.side,
            model.feature_version,
        ),
    )
    loss, output_gradient = loss_and_output_gradient(
        forward.score,
        sample.outcome,
        sample.search_score,
        outcome_loss_weight,
        draw_loss_weight,
        sample.outcome_labeled,
        score_loss_weight,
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
    feature_width = model.feature_width
    input_gradient = (
        hidden1_gradient @ model.hidden1_weights.T
    )[: 2 * feature_width]
    if sample.position.side == RED:
        perspective_gradients = (
            input_gradient[:feature_width],
            input_gradient[feature_width:],
        )
    else:
        perspective_gradients = (
            input_gradient[feature_width:],
            input_gradient[:feature_width],
        )
    feature_gradients = gradients["feature_weights"]
    for perspective in PERSPECTIVES:
        gradient = perspective_gradients[perspective]
        for feature_id in active_features(
            sample.position,
            perspective,
            model.feature_version,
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

    def state_arrays(self) -> Dict[str, np.ndarray]:
        arrays = {}
        for name in PARAMETER_NAMES:
            arrays["adam_first." + name] = self.first_moment[name]
            arrays["adam_second." + name] = self.second_moment[name]
        return arrays

    def load_state(
        self,
        step_number: int,
        first_moment: Dict[str, np.ndarray],
        second_moment: Dict[str, np.ndarray],
    ) -> None:
        self.step_number = step_number
        for name in PARAMETER_NAMES:
            self.first_moment[name] = np.array(
                first_moment[name],
                dtype=np.float64,
                copy=True,
            )
            self.second_moment[name] = np.array(
                second_moment[name],
                dtype=np.float64,
                copy=True,
            )


def evaluate_samples(
    model: NNUEModel,
    samples: Sequence[TrainingSample],
    outcome_loss_weight: float = OUTCOME_LOSS_WEIGHT,
    draw_loss_weight: float = DRAW_LOSS_WEIGHT,
    score_loss_weight: float = SCORE_LOSS_WEIGHT,
) -> dict:
    total_loss = 0.0
    outcome_loss = 0.0
    draw_loss = 0.0
    score_loss = 0.0
    outcome_correct = 0
    outcome_count = 0
    draw_count = 0
    score_error = 0.0
    score_count = 0
    for sample in samples:
        accumulators = full_accumulators(
            model.feature_weights,
            sample.position,
            model.feature_version,
        )
        score = model.score(
            accumulators,
            sample.position.side,
            conditioning_values(
                sample.position,
                sample.position.side,
                model.feature_version,
            ),
        )
        loss, _ = loss_and_output_gradient(
            score,
            sample.outcome,
            sample.search_score,
            outcome_loss_weight,
            draw_loss_weight,
            sample.outcome_labeled,
            score_loss_weight,
        )
        total_loss += loss
        if sample.outcome_labeled and sample.outcome != 0:
            outcome_count += 1
            signed = sample.outcome * score / OUTCOME_SCALE_CP
            outcome_loss += outcome_loss_weight * float(
                np.logaddexp(0.0, -signed)
            )
            if (score > 0.0) == (sample.outcome > 0):
                outcome_correct += 1
        elif (
            sample.outcome_labeled
            and sample.outcome == 0
            and draw_loss_weight > 0.0
        ):
            draw_count += 1
            margin = score / OUTCOME_SCALE_CP
            draw_loss += draw_loss_weight * 0.5 * float(
                np.logaddexp(0.0, -margin)
                + np.logaddexp(0.0, margin)
            )
        target = _score_target(sample.search_score)
        if target is not None:
            difference = (score - target) / SCORE_SCALE_CP
            score_loss += (
                0.5 * score_loss_weight * difference * difference
            )
            score_error += abs(score - target)
            score_count += 1
    count = len(samples)
    return {
        "samples": count,
        "openings": len({sample.opening_id for sample in samples}),
        "total_loss": total_loss / count if count else None,
        "outcome_loss": (
            outcome_loss / outcome_count if outcome_count else None
        ),
        "draw_loss": (
            draw_loss / draw_count if draw_count else None
        ),
        "draw_samples": draw_count,
        "outcome_accuracy": (
            outcome_correct / outcome_count if outcome_count else None
        ),
        "score_loss": score_loss / score_count if score_count else None,
        "score_mae_cp": (
            score_error / score_count if score_count else None
        ),
    }


class TrainingSession:
    def __init__(
        self,
        model: NNUEModel,
        optimizer: AdamOptimizer,
        random: np.random.Generator,
        history: Sequence[dict] = (),
        completed_epoch: int = 0,
        best_validation_loss: Optional[float] = None,
        best_epoch: Optional[int] = None,
        best_model_parameters: Optional[Dict[str, np.ndarray]] = None,
        epochs_without_improvement: int = 0,
        outcome_loss_weight: float = OUTCOME_LOSS_WEIGHT,
        draw_loss_weight: float = DRAW_LOSS_WEIGHT,
        score_loss_weight: float = SCORE_LOSS_WEIGHT,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.random = random
        self.history = list(history)
        self.completed_epoch = completed_epoch
        self.best_validation_loss = best_validation_loss
        self.best_epoch = best_epoch
        self.best_model_parameters = (
            {
                name: value.copy()
                for name, value in best_model_parameters.items()
            }
            if best_model_parameters is not None
            else None
        )
        self.epochs_without_improvement = epochs_without_improvement
        self.outcome_loss_weight = outcome_loss_weight
        self.draw_loss_weight = draw_loss_weight
        self.score_loss_weight = score_loss_weight

    @classmethod
    def new(
        cls,
        model: NNUEModel,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        seed: int = 0,
        outcome_loss_weight: float = OUTCOME_LOSS_WEIGHT,
        draw_loss_weight: float = DRAW_LOSS_WEIGHT,
        score_loss_weight: float = SCORE_LOSS_WEIGHT,
    ) -> "TrainingSession":
        if model.feature_version not in SUPPORTED_FEATURE_VERSIONS:
            raise ValueError("training requires a supported feature version")
        return cls(
            model,
            AdamOptimizer(model, learning_rate),
            np.random.default_rng(seed),
            outcome_loss_weight=outcome_loss_weight,
            draw_loss_weight=draw_loss_weight,
            score_loss_weight=score_loss_weight,
        )


def run_training_session(
    session: TrainingSession,
    train_samples: Sequence[TrainingSample],
    validation_samples: Sequence[TrainingSample] = (),
    target_epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    on_epoch: Optional[Callable[[TrainingSession], None]] = None,
    patience: Optional[int] = None,
) -> List[dict]:
    if not train_samples:
        raise ValueError("training split is empty")
    if target_epochs < session.completed_epoch:
        raise ValueError("target epoch precedes the completed checkpoint")
    if batch_size < 1:
        raise ValueError("invalid training batch size")
    if patience is not None and patience < 1:
        raise ValueError("patience must be at least 1")
    if patience is not None and not validation_samples:
        raise ValueError("early stopping requires validation samples")
    for epoch in range(session.completed_epoch + 1, target_epochs + 1):
        model = session.model
        random = session.random
        optimizer = session.optimizer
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
                    session.outcome_loss_weight,
                    session.draw_loss_weight,
                    session.score_loss_weight,
                )
            for gradient in gradients.values():
                gradient /= len(batch_indices)
            optimizer.step(model, gradients)
            total_loss += batch_loss
        record = {
            "epoch": epoch,
            "online_train_loss": total_loss / len(order),
            "train_post_epoch": evaluate_samples(
                model,
                train_samples,
                session.outcome_loss_weight,
                session.draw_loss_weight,
                session.score_loss_weight,
            ),
            "validation": evaluate_samples(
                model,
                validation_samples,
                session.outcome_loss_weight,
                session.draw_loss_weight,
                session.score_loss_weight,
            ),
        }
        validation_loss = record["validation"]["total_loss"]
        improved = False
        if (
            validation_loss is not None
            and (
                session.best_validation_loss is None
                or validation_loss < session.best_validation_loss
            )
        ):
            session.best_validation_loss = validation_loss
            session.best_epoch = epoch
            session.best_model_parameters = {
                name: getattr(model, name).copy()
                for name in PARAMETER_NAMES
            }
            session.epochs_without_improvement = 0
            improved = True
        elif validation_loss is not None:
            session.epochs_without_improvement += 1
        record["epochs_without_improvement"] = (
            session.epochs_without_improvement
        )
        session.history.append(record)
        session.completed_epoch = epoch
        if on_epoch is not None:
            on_epoch(session)
        if (
            patience is not None
            and not improved
            and session.epochs_without_improvement >= patience
        ):
            break
    return session.history


def train_model(
    model: NNUEModel,
    train_samples: Sequence[TrainingSample],
    validation_samples: Sequence[TrainingSample] = (),
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    seed: int = 0,
    outcome_loss_weight: float = OUTCOME_LOSS_WEIGHT,
    draw_loss_weight: float = DRAW_LOSS_WEIGHT,
    score_loss_weight: float = SCORE_LOSS_WEIGHT,
) -> List[dict]:
    if epochs < 1 or learning_rate <= 0.0:
        raise ValueError("invalid training parameters")
    session = TrainingSession.new(
        model,
        learning_rate,
        seed,
        outcome_loss_weight,
        draw_loss_weight,
        score_loss_weight,
    )
    return run_training_session(
        session,
        train_samples,
        validation_samples,
        epochs,
        batch_size,
    )


class TrainingCheckpoint(NamedTuple):
    session: TrainingSession
    target_epochs: int
    batch_size: int
    learning_rate: float
    seed: int
    datasets: Tuple[DatasetFingerprint, ...]
    patience: Optional[int] = None


def dataset_fingerprints(paths: Sequence[Path]) -> Tuple[DatasetFingerprint, ...]:
    fingerprints = []
    for path in paths:
        size = Path(path).stat().st_size
        if is_shard_catalog(path):
            _, samples = load_shard_catalog(path)
            records = len(samples)
        else:
            reader = TrainingDataReader(path)
            records = reader.record_count
        fingerprints.append(
            DatasetFingerprint(
                sha256_file(path),
                size,
                records,
            )
        )
    return tuple(fingerprints)


def validate_dataset_fingerprints(
    expected: Sequence[DatasetFingerprint],
    actual: Sequence[DatasetFingerprint],
) -> None:
    if len(expected) != len(actual):
        raise ValueError(
            "training dataset count mismatch: expected {}, got {}".format(
                len(expected),
                len(actual),
            )
        )
    for index, (wanted, found) in enumerate(zip(expected, actual)):
        if wanted != found:
            raise ValueError(
                (
                    "training dataset {} mismatch: "
                    "expected sha256={} bytes={} records={}, "
                    "got sha256={} bytes={} records={}"
                ).format(
                    index,
                    wanted.sha256,
                    wanted.bytes,
                    wanted.records,
                    found.sha256,
                    found.bytes,
                    found.records,
                )
            )


def save_checkpoint(
    path: Path,
    checkpoint: TrainingCheckpoint,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    session = checkpoint.session
    current_model = NNUEModel(
        **session.model.parameters(),
        feature_version=session.model.feature_version,
    )
    arrays: Dict[str, np.ndarray] = {
        "metadata": np.frombuffer(
            b"placeholder",
            dtype=np.uint8,
        )
    }
    for name in PARAMETER_NAMES:
        arrays["model." + name] = np.asarray(
            getattr(session.model, name),
            dtype="<f4",
        )
    arrays.update(
        {
            name: np.asarray(value, dtype="<f8")
            for name, value in session.optimizer.state_arrays().items()
        }
    )
    if session.best_model_parameters is not None:
        for name in PARAMETER_NAMES:
            arrays["best." + name] = np.asarray(
                session.best_model_parameters[name],
                dtype="<f4",
            )
    metadata = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "model_format_version": MODEL_FORMAT_VERSION,
        "feature_version": session.model.feature_version,
        "completed_epoch": session.completed_epoch,
        "target_epochs": checkpoint.target_epochs,
        "batch_size": checkpoint.batch_size,
        "learning_rate": checkpoint.learning_rate,
        "seed": checkpoint.seed,
        "outcome_loss_weight": session.outcome_loss_weight,
        "draw_loss_weight": session.draw_loss_weight,
        "score_loss_weight": session.score_loss_weight,
        "optimizer_step": session.optimizer.step_number,
        "rng_state": session.random.bit_generator.state,
        "history": session.history,
        "best_validation_loss": session.best_validation_loss,
        "best_epoch": session.best_epoch,
        "epochs_without_improvement": (
            session.epochs_without_improvement
        ),
        "patience": checkpoint.patience,
        "model_fingerprint": current_model.fingerprint,
        "datasets": [
            {
                "sha256": item.sha256,
                "bytes": item.bytes,
                "records": item.records,
            }
            for item in checkpoint.datasets
        ],
        "has_best_model": session.best_model_parameters is not None,
    }
    metadata_bytes = json.dumps(
        metadata,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    arrays["metadata"] = np.frombuffer(metadata_bytes, dtype=np.uint8)

    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=".{}.".format(path.name),
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def load_checkpoint(path: Path) -> TrainingCheckpoint:
    with np.load(path, allow_pickle=False) as archive:
        if "metadata" not in archive.files:
            raise ValueError("checkpoint is missing metadata")
        try:
            metadata = json.loads(
                archive["metadata"].astype(np.uint8).tobytes().decode("utf-8")
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid checkpoint metadata") from exc
        if metadata.get("checkpoint_version") != CHECKPOINT_VERSION:
            raise ValueError("unsupported checkpoint version")
        if metadata.get("model_format_version") != MODEL_FORMAT_VERSION:
            raise ValueError("checkpoint model format does not match")
        feature_version = metadata.get("feature_version")
        if feature_version not in SUPPORTED_FEATURE_VERSIONS:
            raise ValueError("checkpoint feature version does not match")
        model_arrays = {}
        for name in PARAMETER_NAMES:
            key = "model." + name
            if key not in archive.files:
                raise ValueError("checkpoint is missing {}".format(key))
            model_arrays[name] = np.array(
                archive[key],
                dtype=np.float32,
                copy=True,
            )
        model = NNUEModel(
            **model_arrays,
            feature_version=feature_version,
        )
        learning_rate = float(metadata["learning_rate"])
        outcome_loss_weight = float(
            metadata.get("outcome_loss_weight", OUTCOME_LOSS_WEIGHT)
        )
        if not math.isfinite(outcome_loss_weight) or outcome_loss_weight < 0.0:
            raise ValueError("invalid checkpoint outcome loss weight")
        draw_loss_weight = float(
            metadata.get("draw_loss_weight", DRAW_LOSS_WEIGHT)
        )
        if not math.isfinite(draw_loss_weight) or draw_loss_weight < 0.0:
            raise ValueError("invalid checkpoint draw loss weight")
        score_loss_weight = float(
            metadata.get("score_loss_weight", SCORE_LOSS_WEIGHT)
        )
        if not math.isfinite(score_loss_weight) or score_loss_weight < 0.0:
            raise ValueError("invalid checkpoint score loss weight")
        optimizer = AdamOptimizer(model, learning_rate)
        first_moment = {}
        second_moment = {}
        for name in PARAMETER_NAMES:
            first_key = "adam_first." + name
            second_key = "adam_second." + name
            if first_key not in archive.files or second_key not in archive.files:
                raise ValueError("checkpoint is missing optimizer state")
            first_moment[name] = archive[first_key]
            second_moment[name] = archive[second_key]
        optimizer.load_state(
            int(metadata["optimizer_step"]),
            first_moment,
            second_moment,
        )
        has_best_model = bool(metadata["has_best_model"])
        best_parameters = None
        if has_best_model:
            best_parameters = {}
            for name in PARAMETER_NAMES:
                key = "best." + name
                if key not in archive.files:
                    raise ValueError("checkpoint is missing best model")
                best_parameters[name] = np.array(
                    archive[key],
                    dtype=np.float32,
                    copy=True,
                )
    random = np.random.default_rng()
    random.bit_generator.state = metadata["rng_state"]
    session = TrainingSession(
        model,
        optimizer,
        random,
        metadata["history"],
        int(metadata["completed_epoch"]),
        (
            float(metadata["best_validation_loss"])
            if metadata["best_validation_loss"] is not None
            else None
        ),
        (
            int(metadata["best_epoch"])
            if metadata["best_epoch"] is not None
            else None
        ),
        best_parameters,
        int(metadata.get("epochs_without_improvement", 0)),
        outcome_loss_weight,
        draw_loss_weight,
        score_loss_weight,
    )
    datasets = tuple(
        DatasetFingerprint(
            item["sha256"],
            int(item["bytes"]),
            int(item["records"]),
        )
        for item in metadata["datasets"]
    )
    return TrainingCheckpoint(
        session,
        int(metadata["target_epochs"]),
        int(metadata["batch_size"]),
        learning_rate,
        int(metadata["seed"]),
        datasets,
        (
            int(metadata["patience"])
            if metadata.get("patience") is not None
            else None
        ),
    )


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


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise argparse.ArgumentTypeError("must be nonnegative and finite")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a small NNUE model")
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument(
        "--validation-data",
        type=Path,
        action="append",
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--initial-model",
        type=Path,
        help="start a fresh optimizer from these weights",
    )
    parser.add_argument(
        "--reinterpret-initial-model-features",
        action="store_true",
        help=(
            "treat an older model's parameters as current-version weights "
            "for controlled retraining"
        ),
    )
    parser.add_argument(
        "--initialize-conditioning-from-flat-model",
        action="store_true",
        help=(
            "start king-location conditioning inputs at zero on a "
            "mirrored flat model"
        ),
    )
    parser.add_argument(
        "--initialize-compact-from-full-model",
        action="store_true",
        help=(
            "copy only reachable rows from a mirrored full-table model "
            "without changing scores"
        ),
    )
    parser.add_argument(
        "--initialize-rook-buckets-from-compact-model",
        action="store_true",
        help=(
            "duplicate a compact feature table into rook presence "
            "buckets without changing initial scores"
        ),
    )
    parser.add_argument(
        "--feature-version",
        type=int,
        choices=SUPPORTED_FEATURE_VERSIONS,
        help=(
            "feature encoding for a new model (default: current project "
            "version)"
        ),
    )
    parser.add_argument(
        "--save-every",
        type=_positive_int,
        help="save every N epochs when --checkpoint or --resume is used (default: 1)",
    )
    parser.add_argument("--best-output", type=Path)
    parser.add_argument("--patience", type=_positive_int)
    parser.add_argument(
        "--allow-small-validation",
        action="store_true",
        help="allow smoke training with fewer than two validation openings",
    )
    parser.add_argument("--epochs", type=_positive_int)
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
    )
    parser.add_argument(
        "--learning-rate",
        type=_positive_float,
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--outcome-loss-weight",
        type=_nonnegative_float,
        help="weight of the game-result logistic term (default 1.0)",
    )
    parser.add_argument(
        "--draw-loss-weight",
        type=_nonnegative_float,
        help="weight of the true-draw soft-target logistic term (default 0.0)",
    )
    parser.add_argument(
        "--score-loss-weight",
        type=_nonnegative_float,
        help="weight of the search-score regression term (default 0.5)",
    )
    parser.add_argument(
        "--hidden1-width",
        type=_positive_int,
        default=16,
    )
    parser.add_argument(
        "--hidden2-width",
        type=_positive_int,
        default=32,
    )
    parser.add_argument(
        "--feature-width",
        type=_positive_int,
        default=128,
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.initial_model is not None and args.resume is not None:
            raise ValueError("--initial-model and --resume are mutually exclusive")
        if (
            args.reinterpret_initial_model_features
            and args.initial_model is None
        ):
            raise ValueError(
                "--reinterpret-initial-model-features requires --initial-model"
            )
        if (
            args.reinterpret_initial_model_features
            and (
                args.initialize_conditioning_from_flat_model
                or args.initialize_compact_from_full_model
                or args.initialize_rook_buckets_from_compact_model
            )
        ):
            raise ValueError(
                "--reinterpret-initial-model-features and "
                "feature-initialization options are mutually exclusive"
            )
        if (
            sum(
                (
                    args.initialize_conditioning_from_flat_model,
                    args.initialize_compact_from_full_model,
                    args.initialize_rook_buckets_from_compact_model,
                )
            )
            > 1
        ):
            raise ValueError(
                "feature-initialization options are mutually exclusive"
            )
        if (
            args.initialize_conditioning_from_flat_model
            and args.initial_model is None
        ):
            raise ValueError(
                "--initialize-conditioning-from-flat-model requires --initial-model"
            )
        if (
            args.initialize_compact_from_full_model
            and args.initial_model is None
        ):
            raise ValueError(
                "--initialize-compact-from-full-model requires --initial-model"
            )
        if (
            args.initialize_rook_buckets_from_compact_model
            and args.initial_model is None
        ):
            raise ValueError(
                "--initialize-rook-buckets-from-compact-model requires "
                "--initial-model"
            )
        datasets = load_training_datasets(
            args.data,
            args.validation_data,
        )
        dataset_fingerprints_current = dataset_fingerprints(
            [*args.data, *args.validation_data]
        )
        validation_openings = len(
            {sample.opening_id for sample in datasets.validation}
        )
        formal_validation = not args.allow_small_validation
        if formal_validation and validation_openings < 2:
            raise ValueError(
                (
                    "formal training requires at least two validation "
                    "openings; found {} (use --allow-small-validation "
                    "only for smoke runs)"
                ).format(validation_openings)
            )
        if args.best_output is not None and not datasets.validation:
            raise ValueError(
                "best model selection requires a non-empty validation split"
            )
        if args.patience is not None and not datasets.validation:
            raise ValueError(
                "early stopping requires a non-empty validation split"
            )
        checkpoint_path = (
            args.checkpoint
            if args.checkpoint is not None
            else args.resume
        )
        if args.save_every is not None and checkpoint_path is None:
            raise ValueError(
                "--save-every requires --checkpoint or --resume"
            )
        save_every = 1 if args.save_every is None else args.save_every
        if args.resume is not None:
            loaded = load_checkpoint(args.resume)
            validate_dataset_fingerprints(
                loaded.datasets,
                dataset_fingerprints_current,
            )
            seed = loaded.seed
            batch_size = loaded.batch_size
            learning_rate = loaded.learning_rate
            outcome_loss_weight = loaded.session.outcome_loss_weight
            draw_loss_weight = loaded.session.draw_loss_weight
            score_loss_weight = loaded.session.score_loss_weight
            patience = loaded.patience
            target_epochs = (
                args.epochs
                if args.epochs is not None
                else loaded.target_epochs
            )
            if args.seed is not None and args.seed != seed:
                raise ValueError(
                    "resume seed mismatch: expected {}, got {}".format(
                        seed,
                        args.seed,
                    )
                )
            if (
                args.batch_size is not None
                and args.batch_size != batch_size
            ):
                raise ValueError(
                    "resume batch size mismatch: expected {}, got {}".format(
                        batch_size,
                        args.batch_size,
                    )
                )
            if (
                args.learning_rate is not None
                and args.learning_rate != learning_rate
            ):
                raise ValueError(
                    (
                        "resume learning rate mismatch: "
                        "expected {}, got {}"
                    ).format(learning_rate, args.learning_rate)
                )
            if (
                args.patience is not None
                and args.patience != patience
            ):
                raise ValueError(
                    "resume patience mismatch: expected {}, got {}".format(
                        patience,
                        args.patience,
                    )
                )
            if (
                args.outcome_loss_weight is not None
                and args.outcome_loss_weight != outcome_loss_weight
            ):
                raise ValueError(
                    (
                        "resume outcome loss weight mismatch: "
                        "expected {}, got {}"
                    ).format(
                        outcome_loss_weight,
                        args.outcome_loss_weight,
                    )
                )
            if (
                args.draw_loss_weight is not None
                and args.draw_loss_weight != draw_loss_weight
            ):
                raise ValueError(
                    (
                        "resume draw loss weight mismatch: "
                        "expected {}, got {}"
                    ).format(
                        draw_loss_weight,
                        args.draw_loss_weight,
                    )
                )
            if (
                args.score_loss_weight is not None
                and args.score_loss_weight != score_loss_weight
            ):
                raise ValueError(
                    (
                        "resume score loss weight mismatch: "
                        "expected {}, got {}"
                    ).format(
                        score_loss_weight,
                        args.score_loss_weight,
                    )
                )
            if (
                args.feature_version is not None
                and args.feature_version
                != loaded.session.model.feature_version
            ):
                raise ValueError(
                    "resume feature version mismatch: expected {}, got {}".format(
                        loaded.session.model.feature_version,
                        args.feature_version,
                    )
                )
            if (
                args.feature_width != loaded.session.model.feature_width
                or args.hidden1_width != loaded.session.model.hidden1_width
                or args.hidden2_width != loaded.session.model.hidden2_width
            ):
                raise ValueError(
                    "resume network widths do not match checkpoint"
                )
            session = loaded.session
        else:
            requested_feature_version = args.feature_version
            feature_version = (
                requested_feature_version
                if requested_feature_version is not None
                else FEATURE_VERSION
            )
            initial_model = None
            if args.initial_model is not None:
                loaded_initial = load_model(args.initial_model)
                if args.initialize_conditioning_from_flat_model:
                    initial_model = initialize_conditioning_from_flat_model(
                        loaded_initial
                    )
                    if (
                        requested_feature_version is not None
                        and requested_feature_version
                        != initial_model.feature_version
                    ):
                        raise ValueError(
                            "conditioning initialization produces feature "
                            "version {}, not {}".format(
                                initial_model.feature_version,
                                requested_feature_version,
                            )
                        )
                elif args.initialize_compact_from_full_model:
                    initial_model = initialize_compact_from_full_model(
                        loaded_initial
                    )
                    if (
                        requested_feature_version is not None
                        and requested_feature_version
                        != initial_model.feature_version
                    ):
                        raise ValueError(
                            "compact initialization produces feature "
                            "version {}, not {}".format(
                                initial_model.feature_version,
                                requested_feature_version,
                            )
                        )
                elif args.initialize_rook_buckets_from_compact_model:
                    initial_model = (
                        initialize_rook_buckets_from_compact_model(
                            loaded_initial
                        )
                    )
                    if (
                        requested_feature_version is not None
                        and requested_feature_version
                        != initial_model.feature_version
                    ):
                        raise ValueError(
                            "rook bucket initialization produces feature "
                            "version {}, not {}".format(
                                initial_model.feature_version,
                                requested_feature_version,
                            )
                        )
                else:
                    compact_targets = {
                        MIRROR_FEATURE_VERSION: COMPACT_FEATURE_VERSION,
                        BUCKET_FEATURE_VERSION: (
                            COMPACT_CONDITIONED_FEATURE_VERSION
                        ),
                    }
                    compact_target = compact_targets.get(
                        loaded_initial.feature_version
                    )
                    rook_bucket_target = (
                        ROOK_BUCKET_FEATURE_VERSION
                        if loaded_initial.feature_version
                        == COMPACT_FEATURE_VERSION
                        else None
                    )
                    if (
                        loaded_initial.feature_version != feature_version
                        and rook_bucket_target == feature_version
                    ):
                        initial_model = (
                            initialize_rook_buckets_from_compact_model(
                                loaded_initial
                            )
                        )
                    elif (
                        loaded_initial.feature_version != feature_version
                        and compact_target == feature_version
                    ):
                        initial_model = initialize_compact_from_full_model(
                            loaded_initial
                        )
                    else:
                        if (
                            feature_version
                            in (
                                BUCKET_FEATURE_VERSION,
                                COMPACT_CONDITIONED_FEATURE_VERSION,
                            )
                            and loaded_initial.feature_version
                            != feature_version
                        ):
                            raise ValueError(
                                "conditioned training requires "
                                "--initialize-conditioning-from-flat-model "
                                "before feature version {}".format(
                                    feature_version
                                )
                            )
                        if (
                            loaded_initial.feature_version
                            != feature_version
                            and not args.reinterpret_initial_model_features
                        ):
                            raise ValueError(
                                "initial model uses feature version {}; "
                                "use matching initialization for version {}"
                                .format(
                                    loaded_initial.feature_version,
                                    feature_version,
                                )
                            )
                        initial_model = NNUEModel(
                            **{
                                name: np.array(
                                    value,
                                    dtype=np.float32,
                                    copy=True,
                                )
                                for name, value
                                in loaded_initial.parameters().items()
                            },
                            feature_version=feature_version,
                        )
                feature_version = initial_model.feature_version
            seed = args.seed if args.seed is not None else 0
            batch_size = (
                args.batch_size
                if args.batch_size is not None
                else DEFAULT_BATCH_SIZE
            )
            learning_rate = (
                args.learning_rate
                if args.learning_rate is not None
                else DEFAULT_LEARNING_RATE
            )
            outcome_loss_weight = (
                args.outcome_loss_weight
                if args.outcome_loss_weight is not None
                else OUTCOME_LOSS_WEIGHT
            )
            draw_loss_weight = (
                args.draw_loss_weight
                if args.draw_loss_weight is not None
                else DRAW_LOSS_WEIGHT
            )
            score_loss_weight = (
                args.score_loss_weight
                if args.score_loss_weight is not None
                else SCORE_LOSS_WEIGHT
            )
            target_epochs = (
                args.epochs
                if args.epochs is not None
                else DEFAULT_EPOCHS
            )
            patience = args.patience
            session = TrainingSession.new(
                initial_model
                if initial_model is not None
                else NNUEModel.random(
                    seed,
                    args.hidden1_width,
                    args.hidden2_width,
                    args.feature_width,
                    feature_version,
                ),
                learning_rate,
                seed,
                outcome_loss_weight,
                draw_loss_weight,
                score_loss_weight,
            )

        checkpoint = TrainingCheckpoint(
            session,
            target_epochs,
            batch_size,
            learning_rate,
            seed,
            dataset_fingerprints_current,
            patience,
        )

        def save_periodic_checkpoint(current: TrainingSession) -> None:
            if (
                checkpoint_path is not None
                and current.completed_epoch % save_every == 0
            ):
                save_checkpoint(checkpoint_path, checkpoint)

        history = run_training_session(
            session,
            datasets.train,
            datasets.validation,
            target_epochs,
            batch_size,
            save_periodic_checkpoint,
            patience,
        )
        final_model = NNUEModel(
            **session.model.parameters(),
            feature_version=session.model.feature_version,
        )
        save_model(args.output, final_model)
        if checkpoint_path is not None:
            save_checkpoint(checkpoint_path, checkpoint)
        if args.best_output is not None:
            if session.best_model_parameters is None:
                raise ValueError("no validation result selected a best model")
            best_model = NNUEModel(
                **session.best_model_parameters,
                feature_version=session.model.feature_version,
            )
            save_model(args.best_output, best_model)
    except (OSError, RuntimeError, ValueError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "train_samples": len(datasets.train),
                "validation_samples": len(datasets.validation),
                "validation_openings": validation_openings,
                "formal_validation": formal_validation,
                "completed_epoch": session.completed_epoch,
                "best_validation_loss": session.best_validation_loss,
                "best_epoch": session.best_epoch,
                "feature_version": session.model.feature_version,
                "outcome_loss_weight": session.outcome_loss_weight,
                "draw_loss_weight": session.draw_loss_weight,
                "score_loss_weight": session.score_loss_weight,
                "patience": patience,
                "epochs_without_improvement": (
                    session.epochs_without_improvement
                ),
                "epochs": history,
                "output": str(args.output),
                "checkpoint": (
                    str(checkpoint_path)
                    if checkpoint_path is not None
                    else None
                ),
                "best_output": (
                    str(args.best_output)
                    if args.best_output is not None
                    else None
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
