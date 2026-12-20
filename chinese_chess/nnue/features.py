from __future__ import annotations

from typing import Tuple

import numpy as np

from ..layout import (
    BLACK,
    PIECES_PER_SIDE,
    PIECE_TYPE_COUNT,
    RED,
    SQUARE_COUNT,
    iter_bits,
)
from ..position import Position

FEATURE_VERSION = 1
LEGACY_FEATURE_VERSION = 1
MIRROR_FEATURE_VERSION = 2
BUCKET_FEATURE_VERSION = 3
SUPPORTED_FEATURE_VERSIONS = (
    LEGACY_FEATURE_VERSION,
    MIRROR_FEATURE_VERSION,
    BUCKET_FEATURE_VERSION,
)
FEATURES_PER_PERSPECTIVE = PIECE_TYPE_COUNT * SQUARE_COUNT
FEATURE_COUNT = FEATURES_PER_PERSPECTIVE
CENTER_BUCKET = 0
SIDE_BUCKET = 1
BUCKET_COUNT = 2
PERSPECTIVES = (RED, BLACK)


def feature_count_for_version(feature_version: int) -> int:
    _validate_feature_version(feature_version)
    return FEATURES_PER_PERSPECTIVE


def _validate_feature_version(feature_version: int) -> None:
    if feature_version not in SUPPORTED_FEATURE_VERSIONS:
        raise ValueError("unsupported feature version")


def _local_square(
    square_index: int,
    perspective: int,
    mirrored: bool,
) -> int:
    local_square = (
        square_index
        if perspective == RED
        else SQUARE_COUNT - 1 - square_index
    )
    if mirrored:
        row, _ = divmod(local_square, 9)
        col = square_index % 9 if perspective == RED else 8 - square_index % 9
        local_square = row * 9 + 8 - col
    return local_square


def perspective_is_mirrored(
    position: Position,
    perspective: int,
    feature_version: int = FEATURE_VERSION,
) -> bool:
    _validate_feature_version(feature_version)
    if perspective not in PERSPECTIVES:
        raise ValueError("invalid perspective")
    if feature_version == LEGACY_FEATURE_VERSION:
        return False
    king_square = position.king_square(perspective)
    local_col = king_square % 9
    if perspective == BLACK:
        local_col = 8 - local_col
    return local_col == 5


def perspective_bucket(
    position: Position,
    perspective: int,
    feature_version: int = FEATURE_VERSION,
) -> int:
    _validate_feature_version(feature_version)
    if perspective not in PERSPECTIVES:
        raise ValueError("invalid perspective")
    if feature_version != BUCKET_FEATURE_VERSION:
        return CENTER_BUCKET
    king_square = position.king_square(perspective)
    local_col = king_square % 9
    if perspective == BLACK:
        local_col = 8 - local_col
    if local_col == 5:
        local_col = 3
    return CENTER_BUCKET if local_col == 4 else SIDE_BUCKET


def conditioning_values(
    position: Position,
    side_to_move: int,
    feature_version: int = FEATURE_VERSION,
) -> Tuple[float, ...]:
    if side_to_move not in PERSPECTIVES:
        raise ValueError("invalid side to move")
    if feature_version != BUCKET_FEATURE_VERSION:
        return ()
    return (
        float(
            perspective_bucket(
                position,
                side_to_move,
                feature_version,
            )
        ),
        float(
            perspective_bucket(
                position,
                side_to_move ^ 1,
                feature_version,
            )
        ),
    )


def feature_index(
    piece: int,
    square_index: int,
    perspective: int,
    mirrored: bool = False,
) -> int:
    color = piece // PIECES_PER_SIDE
    piece_type = piece % PIECES_PER_SIDE
    local_piece = (
        piece_type
        if color == perspective
        else PIECES_PER_SIDE + piece_type
    )
    local_square = _local_square(square_index, perspective, mirrored)
    return local_piece * SQUARE_COUNT + local_square


FEATURE_INDICES = tuple(
    tuple(
        tuple(
            tuple(
                feature_index(
                    piece,
                    square_index,
                    perspective,
                    bool(mirror_code & (1 << perspective)),
                )
                for perspective in PERSPECTIVES
            )
            for square_index in range(SQUARE_COUNT)
        )
        for piece in range(PIECE_TYPE_COUNT)
    )
    for mirror_code in range(4)
)


def piece_feature_indices(
    piece: int,
    square_index: int,
) -> Tuple[int, int]:
    return (
        feature_index(piece, square_index, RED),
        feature_index(piece, square_index, BLACK),
    )


def active_features(
    position: Position,
    perspective: int,
    feature_version: int = FEATURE_VERSION,
) -> Tuple[int, ...]:
    if perspective not in PERSPECTIVES:
        raise ValueError("invalid perspective")
    mirrored = perspective_is_mirrored(
        position,
        perspective,
        feature_version,
    )
    features = []
    for piece, mask in enumerate(position.pieces):
        for square_index in iter_bits(mask):
            features.append(
                feature_index(
                    piece,
                    square_index,
                    perspective,
                    mirrored,
                )
            )
    return tuple(features)


def update_piece(
    accumulators: np.ndarray,
    feature_weights: np.ndarray,
    piece: int,
    square_index: int,
    direction: float,
    mirrored: Tuple[bool, bool] = (False, False),
) -> None:
    mirror_code = (
        (1 if mirrored[RED] else 0)
        | (2 if mirrored[BLACK] else 0)
    )
    red_index, black_index = FEATURE_INDICES[mirror_code][piece][square_index]
    if direction > 0.0:
        accumulators[0] += feature_weights[red_index]
        accumulators[1] += feature_weights[black_index]
    else:
        accumulators[0] -= feature_weights[red_index]
        accumulators[1] -= feature_weights[black_index]


def full_accumulators(
    feature_weights: np.ndarray,
    position: Position,
    feature_version: int = FEATURE_VERSION,
) -> np.ndarray:
    accumulators = np.zeros(
        (len(PERSPECTIVES), feature_weights.shape[1]),
        dtype=np.float32,
    )
    mirrored = tuple(
        perspective_is_mirrored(
            position,
            perspective,
            feature_version,
        )
        for perspective in PERSPECTIVES
    )
    mirror_code = (
        (1 if mirrored[RED] else 0)
        | (2 if mirrored[BLACK] else 0)
    )
    indices = FEATURE_INDICES[mirror_code]
    for piece, mask in enumerate(position.pieces):
        for square_index in iter_bits(mask):
            red_index, black_index = indices[piece][square_index]
            accumulators[0] += feature_weights[red_index]
            accumulators[1] += feature_weights[black_index]
    return accumulators
