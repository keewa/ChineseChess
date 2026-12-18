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
FEATURES_PER_PERSPECTIVE = PIECE_TYPE_COUNT * SQUARE_COUNT
FEATURE_COUNT = FEATURES_PER_PERSPECTIVE
PERSPECTIVES = (RED, BLACK)


def feature_index(
    piece: int,
    square_index: int,
    perspective: int,
) -> int:
    color = piece // PIECES_PER_SIDE
    piece_type = piece % PIECES_PER_SIDE
    local_piece = (
        piece_type
        if color == perspective
        else PIECES_PER_SIDE + piece_type
    )
    local_square = (
        square_index
        if perspective == RED
        else SQUARE_COUNT - 1 - square_index
    )
    return local_piece * SQUARE_COUNT + local_square


FEATURE_INDICES = tuple(
    tuple(
        (
            feature_index(piece, square_index, RED),
            feature_index(piece, square_index, BLACK),
        )
        for square_index in range(SQUARE_COUNT)
    )
    for piece in range(PIECE_TYPE_COUNT)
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
) -> Tuple[int, ...]:
    if perspective not in PERSPECTIVES:
        raise ValueError("invalid perspective")
    features = []
    for piece, mask in enumerate(position.pieces):
        for square_index in iter_bits(mask):
            features.append(
                feature_index(piece, square_index, perspective)
            )
    return tuple(features)


def update_piece(
    accumulators: np.ndarray,
    feature_weights: np.ndarray,
    piece: int,
    square_index: int,
    direction: float,
) -> None:
    red_index, black_index = FEATURE_INDICES[piece][square_index]
    if direction > 0.0:
        accumulators[0] += feature_weights[red_index]
        accumulators[1] += feature_weights[black_index]
    else:
        accumulators[0] -= feature_weights[red_index]
        accumulators[1] -= feature_weights[black_index]


def full_accumulators(
    feature_weights: np.ndarray,
    position: Position,
) -> np.ndarray:
    accumulators = np.zeros(
        (len(PERSPECTIVES), feature_weights.shape[1]),
        dtype=np.float32,
    )
    for piece, mask in enumerate(position.pieces):
        for square_index in iter_bits(mask):
            update_piece(
                accumulators,
                feature_weights,
                piece,
                square_index,
                1.0,
            )
    return accumulators
