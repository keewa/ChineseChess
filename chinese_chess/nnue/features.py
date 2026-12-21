from __future__ import annotations

from typing import Tuple

import numpy as np

from ..layout import (
    ADVISOR,
    ADVISOR_TARGETS,
    BLACK,
    CANNON,
    ELEPHANT,
    ELEPHANT_TARGETS,
    HORSE,
    KING,
    KING_TARGETS,
    PAWN,
    PAWN_TARGETS,
    PIECES_PER_SIDE,
    PIECE_TYPE_COUNT,
    RED,
    ROOK,
    SQUARE_COUNT,
    iter_bits,
)
from ..position import Position

LEGACY_FEATURE_VERSION = 1
MIRROR_FEATURE_VERSION = 2
BUCKET_FEATURE_VERSION = 3
COMPACT_FEATURE_VERSION = 4
COMPACT_CONDITIONED_FEATURE_VERSION = 5
COMPACT_BUCKET_FEATURE_VERSION = COMPACT_CONDITIONED_FEATURE_VERSION
ROOK_BUCKET_FEATURE_VERSION = 6
REACHABLE_FEATURE_VERSION = COMPACT_FEATURE_VERSION
FEATURE_VERSION = COMPACT_FEATURE_VERSION
SUPPORTED_FEATURE_VERSIONS = (
    LEGACY_FEATURE_VERSION,
    MIRROR_FEATURE_VERSION,
    BUCKET_FEATURE_VERSION,
    COMPACT_FEATURE_VERSION,
    COMPACT_CONDITIONED_FEATURE_VERSION,
    ROOK_BUCKET_FEATURE_VERSION,
)
FULL_FEATURES_PER_PERSPECTIVE = PIECE_TYPE_COUNT * SQUARE_COUNT
COMPACT_FEATURES_PER_PERSPECTIVE = 692
FEATURES_PER_PERSPECTIVE = COMPACT_FEATURES_PER_PERSPECTIVE
FEATURE_COUNT = FEATURES_PER_PERSPECTIVE
CENTER_BUCKET = 0
SIDE_BUCKET = 1
BUCKET_COUNT = 2
NO_ROOK_BUCKET = 0
HAS_ROOK_BUCKET = 1
ROOK_BUCKET_COUNT = 2
PERSPECTIVES = (RED, BLACK)


def features_per_feature_block_for_version(
    feature_version: int,
) -> int:
    _validate_feature_version(feature_version)
    if feature_version in (
        COMPACT_FEATURE_VERSION,
        COMPACT_CONDITIONED_FEATURE_VERSION,
        ROOK_BUCKET_FEATURE_VERSION,
    ):
        return COMPACT_FEATURES_PER_PERSPECTIVE
    return FULL_FEATURES_PER_PERSPECTIVE


def feature_block_count_for_version(feature_version: int) -> int:
    _validate_feature_version(feature_version)
    if feature_version == ROOK_BUCKET_FEATURE_VERSION:
        return ROOK_BUCKET_COUNT
    return 1


def features_per_perspective_for_version(feature_version: int) -> int:
    return (
        features_per_feature_block_for_version(feature_version)
        * feature_block_count_for_version(feature_version)
    )


def feature_count_for_version(feature_version: int) -> int:
    return features_per_perspective_for_version(feature_version)


def _validate_feature_version(feature_version: int) -> None:
    if feature_version not in SUPPORTED_FEATURE_VERSIONS:
        raise ValueError("unsupported feature version")


def uses_conditioning(feature_version: int) -> bool:
    _validate_feature_version(feature_version)
    return feature_version in (
        BUCKET_FEATURE_VERSION,
        COMPACT_CONDITIONED_FEATURE_VERSION,
    )


def uses_compact_features(feature_version: int) -> bool:
    _validate_feature_version(feature_version)
    return feature_version in (
        COMPACT_FEATURE_VERSION,
        COMPACT_CONDITIONED_FEATURE_VERSION,
        ROOK_BUCKET_FEATURE_VERSION,
    )


def uses_rook_buckets(feature_version: int) -> bool:
    _validate_feature_version(feature_version)
    return feature_version == ROOK_BUCKET_FEATURE_VERSION


def feature_layout_for_version(feature_version: int) -> str:
    _validate_feature_version(feature_version)
    if uses_rook_buckets(feature_version):
        return "reachable_rook_buckets"
    if uses_compact_features(feature_version):
        return "reachable"
    return "full"


def feature_block_offset(feature_version: int, bucket: int) -> int:
    _validate_feature_version(feature_version)
    if bucket < 0 or bucket >= feature_block_count_for_version(
        feature_version
    ):
        raise ValueError("invalid feature bucket")
    return (
        bucket
        * features_per_feature_block_for_version(feature_version)
    )


def rook_bucket(position: Position, perspective: int) -> int:
    if perspective not in PERSPECTIVES:
        raise ValueError("invalid perspective")
    rook_mask = position.pieces[
        perspective * PIECES_PER_SIDE + ROOK
    ]
    return HAS_ROOK_BUCKET if rook_mask else NO_ROOK_BUCKET


def feature_bucket(
    position: Position,
    perspective: int,
    feature_version: int = FEATURE_VERSION,
) -> int:
    _validate_feature_version(feature_version)
    if perspective not in PERSPECTIVES:
        raise ValueError("invalid perspective")
    if not uses_rook_buckets(feature_version):
        return 0
    return rook_bucket(position, perspective)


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
    if not uses_conditioning(feature_version):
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
    if not uses_conditioning(feature_version):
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
    feature_version: int = FEATURE_VERSION,
    bucket: int = 0,
) -> int:
    _validate_feature_version(feature_version)
    bucket_offset = feature_block_offset(feature_version, bucket)
    color = piece // PIECES_PER_SIDE
    piece_type = piece % PIECES_PER_SIDE
    local_piece = (
        piece_type
        if color == perspective
        else PIECES_PER_SIDE + piece_type
    )
    local_square = _local_square(square_index, perspective, mirrored)
    if uses_compact_features(feature_version):
        feature_id = COMPACT_FEATURE_INDEX[local_piece][local_square]
        return feature_id if feature_id < 0 else feature_id + bucket_offset
    return local_piece * SQUARE_COUNT + local_square + bucket_offset


def _reachable_squares(piece_type: int, color: int) -> Tuple[int, ...]:
    if piece_type in (HORSE, ROOK, CANNON):
        return tuple(range(SQUARE_COUNT))
    red_starts = {
        KING: (4,),
        ADVISOR: (3, 5),
        ELEPHANT: (2, 6),
        PAWN: (27, 29, 31, 33, 35),
    }[piece_type]
    starts = red_starts if color == RED else tuple(
        SQUARE_COUNT - 1 - square_index
        for square_index in red_starts
    )
    seen = set(starts)
    pending = list(starts)
    while pending:
        source = pending.pop()
        if piece_type == KING:
            targets = iter_bits(KING_TARGETS[color][source])
        elif piece_type == ADVISOR:
            targets = iter_bits(ADVISOR_TARGETS[color][source])
        elif piece_type == ELEPHANT:
            targets = (
                entry.target
                for entry in ELEPHANT_TARGETS[color][source]
            )
        else:
            targets = iter_bits(PAWN_TARGETS[color][source])
        for target in targets:
            if target not in seen:
                seen.add(target)
                pending.append(target)
    return tuple(sorted(seen))


def _compact_squares_for_local_piece(local_piece: int) -> Tuple[int, ...]:
    # Perspective-local rows keep own pieces on the red side and opponents
    # on the black side, including when the physical colors are reversed.
    color = RED if local_piece < PIECES_PER_SIDE else BLACK
    piece_type = local_piece % PIECES_PER_SIDE
    return _reachable_squares(piece_type, color)


COMPACT_SQUARES_BY_LOCAL_PIECE = tuple(
    _compact_squares_for_local_piece(local_piece)
    for local_piece in range(PIECE_TYPE_COUNT)
)
assert sum(map(len, COMPACT_SQUARES_BY_LOCAL_PIECE)) == (
    COMPACT_FEATURES_PER_PERSPECTIVE
)

_compact_feature_index = []
COMPACT_TO_FULL_FEATURE_INDICES = []
for _local_piece, _squares in enumerate(
    COMPACT_SQUARES_BY_LOCAL_PIECE
):
    _piece_indices = [-1] * SQUARE_COUNT
    for _square_index in _squares:
        _compact_index = len(COMPACT_TO_FULL_FEATURE_INDICES)
        _piece_indices[_square_index] = _compact_index
        COMPACT_TO_FULL_FEATURE_INDICES.append(
            _local_piece * SQUARE_COUNT + _square_index
        )
    _compact_feature_index.append(tuple(_piece_indices))
COMPACT_FEATURE_INDEX = tuple(_compact_feature_index)
COMPACT_TO_FULL_FEATURE_INDICES = tuple(
    COMPACT_TO_FULL_FEATURE_INDICES
)
FULL_TO_COMPACT_FEATURE_INDICES = tuple(
    COMPACT_FEATURE_INDEX[feature_id // SQUARE_COUNT][
        feature_id % SQUARE_COUNT
    ]
    for feature_id in range(FULL_FEATURES_PER_PERSPECTIVE)
)


def _feature_indices(feature_version: int) -> tuple:
    return tuple(
        tuple(
            tuple(
                tuple(
                    feature_index(
                        piece,
                        square_index,
                        perspective,
                        bool(mirror_code & (1 << perspective)),
                        feature_version,
                    )
                    for perspective in PERSPECTIVES
                )
                for square_index in range(SQUARE_COUNT)
            )
            for piece in range(PIECE_TYPE_COUNT)
        )
        for mirror_code in range(4)
    )


FEATURE_INDICES_BY_VERSION = {
    feature_version: _feature_indices(feature_version)
    for feature_version in SUPPORTED_FEATURE_VERSIONS
}
FEATURE_INDICES = FEATURE_INDICES_BY_VERSION[FEATURE_VERSION]


def piece_feature_indices(
    piece: int,
    square_index: int,
    feature_version: int = FEATURE_VERSION,
    buckets: Tuple[int, int] = (0, 0),
) -> Tuple[int, int]:
    return (
        feature_index(
            piece,
            square_index,
            perspective=RED,
            feature_version=feature_version,
            bucket=buckets[RED],
        ),
        feature_index(
            piece,
            square_index,
            perspective=BLACK,
            feature_version=feature_version,
            bucket=buckets[BLACK],
        ),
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
    bucket = feature_bucket(
        position,
        perspective,
        feature_version,
    )
    features = []
    for piece, mask in enumerate(position.pieces):
        for square_index in iter_bits(mask):
            feature_id = feature_index(
                piece,
                square_index,
                perspective,
                mirrored,
                feature_version,
                bucket,
            )
            if feature_id >= 0:
                features.append(feature_id)
    return tuple(features)


def update_piece(
    accumulators: np.ndarray,
    feature_weights: np.ndarray,
    piece: int,
    square_index: int,
    direction: float,
    mirrored: Tuple[bool, bool] = (False, False),
    feature_version: int = FEATURE_VERSION,
    buckets: Tuple[int, int] = (0, 0),
) -> None:
    mirror_code = (
        (1 if mirrored[RED] else 0)
        | (2 if mirrored[BLACK] else 0)
    )
    indices = FEATURE_INDICES_BY_VERSION[feature_version][mirror_code]
    red_index, black_index = indices[piece][square_index]
    red_offset = feature_block_offset(
        feature_version,
        buckets[RED],
    )
    black_offset = feature_block_offset(
        feature_version,
        buckets[BLACK],
    )
    if red_index >= 0:
        red_index += red_offset
        if direction > 0.0:
            accumulators[0] += feature_weights[red_index]
        else:
            accumulators[0] -= feature_weights[red_index]
    if black_index >= 0:
        black_index += black_offset
        if direction > 0.0:
            accumulators[1] += feature_weights[black_index]
        else:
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
    buckets = tuple(
        feature_bucket(
            position,
            perspective,
            feature_version,
        )
        for perspective in PERSPECTIVES
    )
    bucket_offsets = tuple(
        feature_block_offset(feature_version, bucket)
        for bucket in buckets
    )
    indices = FEATURE_INDICES_BY_VERSION[feature_version][mirror_code]
    for piece, mask in enumerate(position.pieces):
        for square_index in iter_bits(mask):
            red_index, black_index = indices[piece][square_index]
            if red_index >= 0:
                accumulators[0] += feature_weights[
                    red_index + bucket_offsets[RED]
                ]
            if black_index >= 0:
                accumulators[1] += feature_weights[
                    black_index + bucket_offsets[BLACK]
                ]
    return accumulators


def compact_feature_weights(feature_weights: np.ndarray) -> np.ndarray:
    if feature_weights.ndim != 2:
        raise ValueError("feature weights must be a matrix")
    if feature_weights.shape[0] != FULL_FEATURES_PER_PERSPECTIVE:
        raise ValueError("feature weights must have 1260 rows")
    rows = np.asarray(
        COMPACT_TO_FULL_FEATURE_INDICES,
        dtype=np.intp,
    )
    return np.array(feature_weights[rows], copy=True)
