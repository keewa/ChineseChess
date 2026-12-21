from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from ..layout import BLACK, RED
from .features import (
    FEATURE_VERSION,
    SUPPORTED_FEATURE_VERSIONS,
    feature_block_count_for_version,
    feature_count_for_version,
    feature_layout_for_version,
    features_per_feature_block_for_version,
    features_per_perspective_for_version,
    uses_conditioning,
)

MODEL_FORMAT_VERSION = 1
FEATURE_WIDTH = 128
HIDDEN1_WIDTH = 16
HIDDEN2_WIDTH = 32
INPUT_WIDTH = FEATURE_WIDTH * 2
PARAMETER_NAMES = (
    "feature_weights",
    "hidden1_weights",
    "hidden1_bias",
    "hidden2_weights",
    "hidden2_bias",
    "output_weights",
    "output_bias",
)


class ForwardPass(NamedTuple):
    inputs: np.ndarray
    hidden1: np.ndarray
    hidden2: np.ndarray
    score: float


def conditioning_count_for_version(feature_version: int) -> int:
    return 2 if uses_conditioning(feature_version) else 0


class NNUEModel:
    def __init__(
        self,
        feature_weights: np.ndarray,
        hidden1_weights: np.ndarray,
        hidden1_bias: np.ndarray,
        hidden2_weights: np.ndarray,
        hidden2_bias: np.ndarray,
        output_weights: np.ndarray,
        output_bias: np.ndarray,
        feature_version: int = FEATURE_VERSION,
    ) -> None:
        self.feature_weights = feature_weights
        self.hidden1_weights = hidden1_weights
        self.hidden1_bias = hidden1_bias
        self.hidden2_weights = hidden2_weights
        self.hidden2_bias = hidden2_bias
        self.output_weights = output_weights
        self.output_bias = output_bias
        if feature_version not in SUPPORTED_FEATURE_VERSIONS:
            raise ValueError("unsupported feature version")
        self.feature_version = int(feature_version)
        self._validate()
        self.fingerprint = self._calculate_fingerprint()

    @classmethod
    def random(
        cls,
        seed: int = 0,
        hidden1_width: int = HIDDEN1_WIDTH,
        hidden2_width: int = HIDDEN2_WIDTH,
        feature_width: int = FEATURE_WIDTH,
        feature_version: int = FEATURE_VERSION,
    ) -> "NNUEModel":
        if feature_width < 1 or hidden1_width < 1 or hidden2_width < 1:
            raise ValueError("network widths must be positive")
        feature_count = feature_count_for_version(feature_version)
        input_width = (
            2 * feature_width
            + conditioning_count_for_version(feature_version)
        )
        generator = np.random.default_rng(seed)
        return cls(
            generator.normal(
                0.0,
                0.05,
                (feature_count, feature_width),
            ).astype(np.float32),
            generator.normal(
                0.0,
                0.05,
                (input_width, hidden1_width),
            ).astype(np.float32),
            np.zeros(hidden1_width, dtype=np.float32),
            generator.normal(
                0.0,
                0.05,
                (hidden1_width, hidden2_width),
            ).astype(np.float32),
            np.zeros(hidden2_width, dtype=np.float32),
            generator.normal(
                0.0,
                0.05,
                (hidden2_width, 1),
            ).astype(np.float32),
            np.zeros(1, dtype=np.float32),
            feature_version,
        )

    def _validate(self) -> None:
        feature_count = feature_count_for_version(self.feature_version)
        if (
            not isinstance(self.feature_weights, np.ndarray)
            or self.feature_weights.ndim != 2
            or self.feature_weights.shape[0] != feature_count
            or self.feature_weights.shape[1] < 1
            or not isinstance(self.hidden1_weights, np.ndarray)
            or self.hidden1_weights.ndim != 2
            or not isinstance(self.hidden2_weights, np.ndarray)
            or self.hidden2_weights.ndim != 2
        ):
            raise ValueError("network weights must be matrices")
        self.feature_width = int(self.feature_weights.shape[1])
        self.conditioning_width = conditioning_count_for_version(
            self.feature_version
        )
        self.input_width = (
            self.feature_width * 2 + self.conditioning_width
        )
        self.hidden1_width = int(self.hidden1_weights.shape[1])
        self.hidden2_width = int(self.hidden2_weights.shape[1])
        expected = {
            "feature_weights": (feature_count, self.feature_width),
            "hidden1_weights": (self.input_width, self.hidden1_width),
            "hidden1_bias": (self.hidden1_width,),
            "hidden2_weights": (self.hidden1_width, self.hidden2_width),
            "hidden2_bias": (self.hidden2_width,),
            "output_weights": (self.hidden2_width, 1),
            "output_bias": (1,),
        }
        for name in PARAMETER_NAMES:
            value = getattr(self, name)
            if not isinstance(value, np.ndarray):
                raise ValueError("{} must be a numpy array".format(name))
            if value.shape != expected[name]:
                raise ValueError("{} has an invalid shape".format(name))
            if value.dtype.kind != "f" or value.dtype.itemsize != 4:
                raise ValueError("{} must use float32 values".format(name))
            if not np.isfinite(value).all():
                raise ValueError("{} contains non-finite values".format(name))

    def _calculate_fingerprint(self) -> str:
        digest = hashlib.sha256()
        for name in PARAMETER_NAMES:
            value = getattr(self, name)
            digest.update(name.encode("ascii"))
            digest.update(str(value.shape).encode("ascii"))
            digest.update(np.asarray(value, dtype="<f4").tobytes())
        return digest.hexdigest()

    def parameters(self) -> Dict[str, np.ndarray]:
        return {
            name: getattr(self, name)
            for name in PARAMETER_NAMES
        }

    def freeze(self) -> "NNUEModel":
        for value in self.parameters().values():
            value.setflags(write=False)
        return self

    def forward(
        self,
        accumulators: np.ndarray,
        side_to_move: int,
        context: Optional[Sequence[float]] = None,
    ) -> ForwardPass:
        if side_to_move == RED:
            order = (RED, BLACK)
        elif side_to_move == BLACK:
            order = (BLACK, RED)
        else:
            raise ValueError("invalid side to move")
        base_inputs = accumulators[list(order)].reshape(-1)
        if self.conditioning_width:
            if context is None or len(context) != self.conditioning_width:
                raise ValueError("missing or invalid conditioning values")
            inputs = np.empty(
                self.input_width,
                dtype=np.float32,
            )
            inputs[: base_inputs.size] = base_inputs
            inputs[base_inputs.size :] = context
        else:
            inputs = base_inputs
        hidden1 = np.maximum(
            inputs @ self.hidden1_weights + self.hidden1_bias,
            0.0,
        )
        hidden2 = np.maximum(
            hidden1 @ self.hidden2_weights + self.hidden2_bias,
            0.0,
        )
        output = hidden2 @ self.output_weights + self.output_bias
        score = float(output[0])
        return ForwardPass(inputs, hidden1, hidden2, score)

    def score(
        self,
        accumulators: np.ndarray,
        side_to_move: int,
        context: Optional[Sequence[float]] = None,
    ) -> float:
        if side_to_move == RED:
            if self.conditioning_width:
                if context is None or len(context) != self.conditioning_width:
                    raise ValueError("missing or invalid conditioning values")
                inputs = np.empty(
                    self.input_width,
                    dtype=np.float32,
                )
                width = self.feature_width
                inputs[: width * 2] = accumulators.reshape(-1)
                inputs[width * 2 :] = context
            else:
                inputs = accumulators.reshape(-1)
        elif side_to_move == BLACK:
            width = self.feature_width
            inputs = np.empty(self.input_width, dtype=np.float32)
            inputs[:width] = accumulators[1]
            inputs[width : width * 2] = accumulators[0]
            if self.conditioning_width:
                if context is None or len(context) != self.conditioning_width:
                    raise ValueError("missing or invalid conditioning values")
                inputs[width * 2 :] = context
            elif self.input_width != width * 2:
                raise ValueError("invalid input width")
        else:
            raise ValueError("invalid side to move")
        hidden1 = inputs @ self.hidden1_weights + self.hidden1_bias
        np.maximum(hidden1, 0.0, out=hidden1)
        hidden2 = hidden1 @ self.hidden2_weights + self.hidden2_bias
        np.maximum(hidden2, 0.0, out=hidden2)
        output = hidden2 @ self.output_weights + self.output_bias
        return float(output[0])


def _metadata_bytes(model: NNUEModel) -> bytes:
    metadata = {
        "format": "chinese-chess-nnue",
        "format_version": MODEL_FORMAT_VERSION,
        "feature_version": model.feature_version,
        "feature_count": feature_count_for_version(
            model.feature_version
        ),
        "features_per_perspective": (
            features_per_perspective_for_version(
                model.feature_version
            )
        ),
        "feature_blocks": feature_block_count_for_version(
            model.feature_version
        ),
        "features_per_block": (
            features_per_feature_block_for_version(
                model.feature_version
            )
        ),
        "feature_layout": feature_layout_for_version(
            model.feature_version
        ),
        "conditioning_features": model.conditioning_width,
        "feature_width": model.feature_width,
        "hidden1_width": model.hidden1_width,
        "hidden2_width": model.hidden2_width,
        "score_unit": "centipawn",
        "score_perspective": "side_to_move",
        "weight_dtype": "float32-little-endian",
    }
    return json.dumps(
        metadata,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def save_model(path: Path, model: NNUEModel) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        name: np.asarray(value, dtype="<f4")
        for name, value in model.parameters().items()
    }
    metadata = np.frombuffer(_metadata_bytes(model), dtype=np.uint8)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=".{}.".format(path.name),
        suffix=".npz",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez(stream, metadata=metadata, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def load_model(path: Path) -> NNUEModel:
    with np.load(path, allow_pickle=False) as archive:
        expected_keys = {"metadata", *PARAMETER_NAMES}
        if set(archive.files) != expected_keys:
            raise ValueError("model file has unexpected array names")
        metadata_array = archive["metadata"]
        try:
            metadata = json.loads(
                metadata_array.astype(np.uint8).tobytes().decode("utf-8")
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid model metadata") from exc
        if not isinstance(metadata, dict):
            raise ValueError("model metadata must be an object")
        if metadata.get("format") != "chinese-chess-nnue":
            raise ValueError("invalid model format")
        if metadata.get("format_version") != MODEL_FORMAT_VERSION:
            raise ValueError("unsupported model format version")
        feature_version = metadata.get("feature_version")
        if feature_version not in SUPPORTED_FEATURE_VERSIONS:
            raise ValueError("model uses a different feature version")
        arrays = {
            name: np.array(archive[name], dtype=np.float32, copy=True)
            for name in PARAMETER_NAMES
        }
    model = NNUEModel(**arrays, feature_version=feature_version)
    if metadata.get("hidden1_width") != model.hidden1_width:
        raise ValueError("model metadata hidden1 width does not match weights")
    if metadata.get("hidden2_width") != model.hidden2_width:
        raise ValueError("model metadata hidden2 width does not match weights")
    if metadata.get("feature_width") != model.feature_width:
        raise ValueError(
            "model metadata feature width does not match weights"
        )
    if metadata.get("conditioning_features", 0) != model.conditioning_width:
        raise ValueError(
            "model metadata conditioning features do not match weights"
        )
    if metadata.get("feature_count") != feature_count_for_version(
        model.feature_version
    ):
        raise ValueError(
            "model metadata feature count does not match weights"
        )
    if metadata.get(
        "features_per_perspective"
    ) != features_per_perspective_for_version(model.feature_version):
        raise ValueError(
            "model metadata features per perspective do not match weights"
        )
    expected_blocks = feature_block_count_for_version(model.feature_version)
    if metadata.get("feature_blocks", 1) != expected_blocks:
        raise ValueError(
            "model metadata feature blocks do not match weights"
        )
    expected_rows_per_block = features_per_feature_block_for_version(
        model.feature_version
    )
    recorded_rows_per_block = metadata.get("features_per_block")
    if (
        recorded_rows_per_block is not None
        and recorded_rows_per_block != expected_rows_per_block
    ):
        raise ValueError(
            "model metadata features per block do not match weights"
        )
    recorded_layout = metadata.get("feature_layout")
    expected_layout = feature_layout_for_version(model.feature_version)
    if recorded_layout is not None and recorded_layout != expected_layout:
        raise ValueError(
            "model metadata feature layout does not match weights"
        )
    return model.freeze()
