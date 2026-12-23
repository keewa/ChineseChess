from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..layout import (
    ADVISOR,
    ADVISOR_TARGETS,
    BLACK,
    CANNON,
    ELEPHANT,
    ELEPHANT_TARGETS,
    HORSE,
    HORSE_TARGETS,
    KING,
    KING_TARGETS,
    PAWN,
    PAWN_TARGETS,
    PIECES_PER_SIDE,
    PIECE_TYPE_COUNT,
    RED,
    RAYS,
    ROOK,
    SQUARE_COUNT,
    iter_bits,
)
from ..position import Position

COMPACT_FEATURE_VERSION = 4
FEATURE_VERSION = COMPACT_FEATURE_VERSION
SUPPORTED_FEATURE_VERSIONS = (COMPACT_FEATURE_VERSION,)
COMPACT_FEATURES_PER_PERSPECTIVE = 692
RELATION_PIECE_TYPES = (KING, HORSE, ROOK, CANNON)
RELATION_TARGET_PIECE_TYPES = (ROOK, HORSE, CANNON, KING)
RELATION_TARGET_INDEX = {
    piece_type: index
    for index, piece_type in enumerate(RELATION_TARGET_PIECE_TYPES)
}
RELATION_ROLE_COUNT = 4
RELATION_COUNT_LEVELS = 3
RELATION_TARGET_COUNT = len(RELATION_TARGET_PIECE_TYPES)
RELATION_AGGREGATE_FEATURES = (
    RELATION_ROLE_COUNT * RELATION_COUNT_LEVELS
)
RELATION_TARGET_FEATURES = (
    RELATION_ROLE_COUNT
    * RELATION_TARGET_COUNT
    * RELATION_COUNT_LEVELS
)
RELATION_FEATURES_PER_PERSPECTIVE = RELATION_AGGREGATE_FEATURES
RELATION_WITH_TARGET_FEATURES_PER_PERSPECTIVE = (
    RELATION_AGGREGATE_FEATURES + RELATION_TARGET_FEATURES
)
SUPPORTED_RELATION_FEATURES = (
    0,
    RELATION_AGGREGATE_FEATURES,
    RELATION_WITH_TARGET_FEATURES_PER_PERSPECTIVE,
)
FEATURES_PER_PERSPECTIVE = COMPACT_FEATURES_PER_PERSPECTIVE
FEATURE_COUNT = FEATURES_PER_PERSPECTIVE
PERSPECTIVES = (RED, BLACK)


def _validate_feature_version(feature_version: int) -> None:
    if feature_version != COMPACT_FEATURE_VERSION:
        raise ValueError("unsupported feature version")


def _validate_relation_features(relation_features: int) -> None:
    if relation_features not in SUPPORTED_RELATION_FEATURES:
        raise ValueError("invalid relation feature count")


def relation_count_width(relation_features: int) -> int:
    _validate_relation_features(relation_features)
    if relation_features == 0:
        return 0
    if relation_features == RELATION_AGGREGATE_FEATURES:
        return RELATION_ROLE_COUNT
    return RELATION_ROLE_COUNT * RELATION_TARGET_COUNT


def relation_feature_layout(relation_features: int) -> str:
    _validate_relation_features(relation_features)
    if relation_features == RELATION_WITH_TARGET_FEATURES_PER_PERSPECTIVE:
        return "aggregate_and_target"
    return "aggregate" if relation_features else "none"


def features_per_feature_block_for_version(feature_version: int) -> int:
    _validate_feature_version(feature_version)
    return COMPACT_FEATURES_PER_PERSPECTIVE


def feature_block_count_for_version(feature_version: int) -> int:
    _validate_feature_version(feature_version)
    return 1


def features_per_perspective_for_version(
    feature_version: int,
    relation_features: int = 0,
) -> int:
    _validate_feature_version(feature_version)
    _validate_relation_features(relation_features)
    return COMPACT_FEATURES_PER_PERSPECTIVE + relation_features


def feature_count_for_version(
    feature_version: int,
    relation_features: int = 0,
) -> int:
    return features_per_perspective_for_version(
        feature_version,
        relation_features,
    )


def feature_layout_for_version(
    feature_version: int,
    relation_features: int = 0,
) -> str:
    _validate_feature_version(feature_version)
    _validate_relation_features(relation_features)
    if relation_features == RELATION_WITH_TARGET_FEATURES_PER_PERSPECTIVE:
        return "reachable_with_relation_targets"
    return (
        "reachable_with_relations"
        if relation_features
        else "reachable"
    )


def relation_feature_offset() -> int:
    return COMPACT_FEATURES_PER_PERSPECTIVE


def relation_target_feature_offset() -> int:
    return relation_feature_offset() + RELATION_AGGREGATE_FEATURES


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
    king_square = position.king_square(perspective)
    local_col = king_square % 9
    if perspective == BLACK:
        local_col = 8 - local_col
    return local_col == 5


def conditioning_values(
    position: Position,
    side_to_move: int,
    feature_version: int = FEATURE_VERSION,
) -> Tuple[float, ...]:
    _validate_feature_version(feature_version)
    if side_to_move not in PERSPECTIVES:
        raise ValueError("invalid side to move")
    return ()


def feature_index(
    piece: int,
    square_index: int,
    perspective: int,
    mirrored: bool = False,
    feature_version: int = FEATURE_VERSION,
) -> int:
    _validate_feature_version(feature_version)
    color = piece // PIECES_PER_SIDE
    piece_type = piece % PIECES_PER_SIDE
    local_piece = (
        piece_type
        if color == perspective
        else PIECES_PER_SIDE + piece_type
    )
    local_square = _local_square(square_index, perspective, mirrored)
    return COMPACT_FEATURE_INDEX[local_piece][local_square]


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
_next_compact_index = 0
for _local_piece, _squares in enumerate(
    COMPACT_SQUARES_BY_LOCAL_PIECE
):
    _piece_indices = [-1] * SQUARE_COUNT
    for _square_index in _squares:
        _piece_indices[_square_index] = _next_compact_index
        _next_compact_index += 1
    _compact_feature_index.append(tuple(_piece_indices))
COMPACT_FEATURE_INDEX = tuple(_compact_feature_index)


def _build_horse_relation_source_masks() -> Tuple[int, ...]:
    masks = [0] * SQUARE_COUNT
    for color in PERSPECTIVES:
        for source, entries in enumerate(HORSE_TARGETS[color]):
            for entry in entries:
                masks[entry.target] |= 1 << source
                masks[entry.blocker] |= 1 << source
    return tuple(masks)


HORSE_RELATION_SOURCE_MASKS = _build_horse_relation_source_masks()
RELATION_RAY_MASKS = tuple(
    tuple(
        sum(1 << square_index for square_index in ray)
        for ray in rays
    )
    for rays in RAYS
)


def _build_horse_relation_bitboard_attacks() -> tuple:
    by_source = []
    for source in range(SQUARE_COUNT):
        by_leg = {}
        for entry in HORSE_TARGETS[RED][source]:
            by_leg[entry.blocker] = (
                by_leg.get(entry.blocker, 0)
                | (1 << entry.target)
            )
        by_source.append(tuple(by_leg.items()))
    return tuple(by_source)


HORSE_RELATION_BITBOARD_ATTACKS = (
    _build_horse_relation_bitboard_attacks()
)


def _nearest_ray_square(mask: int, high_first: bool) -> int:
    if not mask:
        return -1
    if high_first:
        return mask.bit_length() - 1
    return (mask & -mask).bit_length() - 1


def _relation_attacks_bitboard(
    position: Position,
    color: int,
    piece_type: int,
    source: int,
) -> int:
    occupied = position.all_occupied
    if piece_type == KING:
        attacks = KING_TARGETS[color][source] & occupied
        for direction in (0, 1):
            ray = occupied & RELATION_RAY_MASKS[source][direction]
            target = _nearest_ray_square(ray, direction == 0)
            if (
                target >= 0
                and target != RAYS[source][direction][0]
                and position.piece_at(target)
                == (color ^ 1) * PIECES_PER_SIDE + KING
            ):
                attacks |= 1 << target
        return attacks
    if piece_type == HORSE:
        attacks = 0
        for leg, targets in HORSE_RELATION_BITBOARD_ATTACKS[source]:
            if position.piece_at(leg) is None:
                attacks |= targets
        return attacks
    if piece_type == ROOK:
        attacks = 0
        for direction in range(4):
            ray = occupied & RELATION_RAY_MASKS[source][direction]
            target = _nearest_ray_square(
                ray,
                direction in (0, 2),
            )
            if target >= 0:
                attacks |= 1 << target
        return attacks
    if piece_type == CANNON:
        attacks = 0
        for direction in range(4):
            ray = occupied & RELATION_RAY_MASKS[source][direction]
            first = _nearest_ray_square(
                ray,
                direction in (0, 2),
            )
            if first < 0:
                continue
            second = _nearest_ray_square(
                ray & ~(1 << first),
                direction in (0, 2),
            )
            if second >= 0:
                attacks |= 1 << second
        return attacks
    raise ValueError("unsupported relation source piece")


def global_relation_counts_bitboard(
    position: Position,
    relation_features: int,
) -> Tuple[int, ...]:
    _validate_relation_features(relation_features)
    if not relation_features:
        return ()
    split_counts = [0] * (
        RELATION_ROLE_COUNT * RELATION_TARGET_COUNT
    )
    for color in PERSPECTIVES:
        for piece_type in RELATION_PIECE_TYPES:
            source_mask = position.pieces[
                color * PIECES_PER_SIDE + piece_type
            ]
            while source_mask:
                source_bit = source_mask & -source_mask
                source = source_bit.bit_length() - 1
                source_mask ^= source_bit
                attacks = _relation_attacks_bitboard(
                    position,
                    color,
                    piece_type,
                    source,
                )
                for target_type in RELATION_PIECE_TYPES:
                    target_index = RELATION_TARGET_INDEX[target_type]
                    own = (
                        attacks
                        & position.pieces[
                            color * PIECES_PER_SIDE + target_type
                        ]
                    ).bit_count()
                    enemy = (
                        attacks
                        & position.pieces[
                            (color ^ 1) * PIECES_PER_SIDE + target_type
                        ]
                    ).bit_count()
                    split_counts[
                        (2 + color) * RELATION_TARGET_COUNT
                        + target_index
                    ] += own
                    split_counts[
                        color * RELATION_TARGET_COUNT + target_index
                    ] += enemy
    if relation_features == RELATION_AGGREGATE_FEATURES:
        return tuple(
            sum(
                split_counts[
                    role * RELATION_TARGET_COUNT :
                    (role + 1) * RELATION_TARGET_COUNT
                ]
            )
            for role in range(RELATION_ROLE_COUNT)
        )
    return tuple(split_counts)


def _relation_key_piece(piece: int) -> bool:
    return (
        piece % PIECES_PER_SIDE
        in RELATION_PIECE_TYPES
    )


def _record_relation(
    counts: list,
    attacker_color: int,
    target_piece: int,
    relation_features: int,
) -> None:
    if not _relation_key_piece(target_piece):
        return
    target_color = target_piece // PIECES_PER_SIDE
    if target_color == attacker_color:
        role = 2 + attacker_color
    else:
        role = attacker_color
    if relation_features == RELATION_AGGREGATE_FEATURES:
        counts[role] += 1
        return
    target_index = RELATION_TARGET_INDEX[
        target_piece % PIECES_PER_SIDE
    ]
    counts[role * RELATION_TARGET_COUNT + target_index] += 1


def _relation_source_counts_scan(
    position: Position,
    piece: int,
    square_index: int,
    relation_features: int = RELATION_AGGREGATE_FEATURES,
) -> Tuple[int, ...]:
    _validate_relation_features(relation_features)
    if position.piece_at(square_index) != piece:
        raise ValueError("relation source does not match the position")
    if not _relation_key_piece(piece):
        raise ValueError("piece has no relation features")
    counts = [0] * relation_count_width(relation_features)
    if not counts:
        return ()
    color = piece // PIECES_PER_SIDE
    piece_type = piece % PIECES_PER_SIDE
    if piece_type == KING:
        mask = KING_TARGETS[color][square_index]
        for target_square in iter_bits(mask):
            target_piece = position.piece_at(target_square)
            if target_piece is not None:
                _record_relation(
                    counts,
                    color,
                    target_piece,
                    relation_features,
                )
        for direction in (0, 1):
            for distance, target_square in enumerate(
                RAYS[square_index][direction]
            ):
                target_piece = position.piece_at(target_square)
                if target_piece is not None:
                    if (
                        distance > 0
                        and target_piece
                        == (color ^ 1) * PIECES_PER_SIDE + KING
                    ):
                        _record_relation(
                            counts,
                            color,
                            target_piece,
                            relation_features,
                        )
                    break
    elif piece_type == HORSE:
        for entry in HORSE_TARGETS[color][square_index]:
            if position.piece_at(entry.blocker) is not None:
                continue
            target_piece = position.piece_at(entry.target)
            if target_piece is not None:
                _record_relation(
                    counts,
                    color,
                    target_piece,
                    relation_features,
                )
    elif piece_type == ROOK:
        for ray in RAYS[square_index]:
            for target_square in ray:
                target_piece = position.piece_at(target_square)
                if target_piece is not None:
                    _record_relation(
                        counts,
                        color,
                        target_piece,
                        relation_features,
                    )
                    break
    elif piece_type == CANNON:
        for ray in RAYS[square_index]:
            screen_found = False
            for target_square in ray:
                target_piece = position.piece_at(target_square)
                if target_piece is None:
                    continue
                if not screen_found:
                    screen_found = True
                    continue
                _record_relation(
                    counts,
                    color,
                    target_piece,
                    relation_features,
                )
                break
    return tuple(counts)


def relation_source_counts(
    position: Position,
    piece: int,
    square_index: int,
    relation_features: int = RELATION_AGGREGATE_FEATURES,
) -> Tuple[int, ...]:
    _validate_relation_features(relation_features)
    if position.piece_at(square_index) != piece:
        raise ValueError("relation source does not match the position")
    if not _relation_key_piece(piece):
        raise ValueError("piece has no relation features")
    if not relation_features:
        return ()
    color = piece // PIECES_PER_SIDE
    piece_type = piece % PIECES_PER_SIDE
    attacks = _relation_attacks_bitboard(
        position,
        color,
        piece_type,
        square_index,
    )
    split_counts = [0] * (
        RELATION_ROLE_COUNT * RELATION_TARGET_COUNT
    )
    for target_type in RELATION_PIECE_TYPES:
        target_index = RELATION_TARGET_INDEX[target_type]
        own = (
            attacks
            & position.pieces[
                color * PIECES_PER_SIDE + target_type
            ]
        ).bit_count()
        enemy = (
            attacks
            & position.pieces[
                (color ^ 1) * PIECES_PER_SIDE + target_type
            ]
        ).bit_count()
        split_counts[
            (2 + color) * RELATION_TARGET_COUNT + target_index
        ] = own
        split_counts[
            color * RELATION_TARGET_COUNT + target_index
        ] = enemy
    if relation_features == RELATION_AGGREGATE_FEATURES:
        return tuple(
            sum(
                split_counts[
                    role * RELATION_TARGET_COUNT :
                    (role + 1) * RELATION_TARGET_COUNT
                ]
            )
            for role in range(RELATION_ROLE_COUNT)
        )
    return tuple(split_counts)


def global_relation_counts(
    position: Position,
    relation_features: int = RELATION_AGGREGATE_FEATURES,
) -> Tuple[int, ...]:
    _validate_relation_features(relation_features)
    counts = [0] * relation_count_width(relation_features)
    for piece_type in RELATION_PIECE_TYPES:
        for color in PERSPECTIVES:
            piece = color * PIECES_PER_SIDE + piece_type
            for square_index in iter_bits(position.pieces[piece]):
                source_counts = _relation_source_counts_scan(
                    position,
                    piece,
                    square_index,
                    relation_features,
                )
                for index in range(len(counts)):
                    counts[index] += source_counts[index]
    return tuple(counts)


def relation_source_map(
    position: Position,
    relation_features: int = RELATION_AGGREGATE_FEATURES,
) -> dict:
    _validate_relation_features(relation_features)
    contributions = {}
    for piece_type in RELATION_PIECE_TYPES:
        for color in PERSPECTIVES:
            piece = color * PIECES_PER_SIDE + piece_type
            for square_index in iter_bits(position.pieces[piece]):
                contributions[square_index] = (
                    piece,
                    relation_source_counts(
                        position,
                        piece,
                        square_index,
                        relation_features,
                    ),
                )
    return contributions


def relation_role_counts(
    counts: Tuple[int, ...],
    perspective: int,
) -> Tuple[int, int, int, int]:
    if perspective not in PERSPECTIVES:
        raise ValueError("invalid perspective")
    if len(counts) == RELATION_ROLE_COUNT * RELATION_TARGET_COUNT:
        counts = tuple(
            sum(
                counts[
                    role * RELATION_TARGET_COUNT :
                    (role + 1) * RELATION_TARGET_COUNT
                ]
            )
            for role in range(RELATION_ROLE_COUNT)
        )
    if len(counts) != RELATION_ROLE_COUNT:
        raise ValueError("invalid relation count layout")
    if perspective == RED:
        return counts
    return (counts[1], counts[0], counts[3], counts[2])


def relation_target_role_counts(
    counts: Tuple[int, ...],
    perspective: int,
) -> Tuple[int, ...]:
    if perspective not in PERSPECTIVES:
        raise ValueError("invalid perspective")
    if len(counts) != RELATION_ROLE_COUNT * RELATION_TARGET_COUNT:
        raise ValueError("relation target counts are unavailable")
    role_order = (
        (0, 1, 2, 3)
        if perspective == RED
        else (1, 0, 3, 2)
    )
    return tuple(
        counts[physical_role * RELATION_TARGET_COUNT + target]
        for physical_role in role_order
        for target in range(RELATION_TARGET_COUNT)
    )


def relation_feature_index(
    perspective: int,
    role: int,
    count: int,
    target_piece_type: Optional[int] = None,
) -> int:
    if perspective not in PERSPECTIVES:
        raise ValueError("invalid perspective")
    if role < 0 or role >= RELATION_ROLE_COUNT:
        raise ValueError("invalid relation role")
    if count <= 0:
        return -1
    level = min(count, RELATION_COUNT_LEVELS) - 1
    if target_piece_type is not None:
        target_index = RELATION_TARGET_INDEX.get(target_piece_type)
        if target_index is None:
            raise ValueError("invalid relation target piece type")
        return (
            relation_target_feature_offset()
            + (
                role * RELATION_TARGET_COUNT + target_index
            )
            * RELATION_COUNT_LEVELS
            + level
        )
    return (
        relation_feature_offset()
        + role * RELATION_COUNT_LEVELS
        + level
    )


def active_relation_features(
    position: Position,
    perspective: int,
    relation_features: int = 0,
) -> Tuple[int, ...]:
    _validate_relation_features(relation_features)
    if relation_features == 0:
        return ()
    return active_relation_features_from_counts(
        global_relation_counts_bitboard(position, relation_features),
        perspective,
        relation_features,
    )


def active_relation_features_from_counts(
    relation_counts: Tuple[int, ...],
    perspective: int,
    relation_features: int,
) -> Tuple[int, ...]:
    _validate_relation_features(relation_features)
    if relation_features == 0:
        return ()
    role_counts = relation_role_counts(
        relation_counts,
        perspective,
    )
    features = [
        feature_id
        for role, count in enumerate(role_counts)
        for feature_id in (
            relation_feature_index(perspective, role, count),
        )
        if feature_id >= 0
    ]
    if (
        relation_features
        == RELATION_WITH_TARGET_FEATURES_PER_PERSPECTIVE
    ):
        target_counts = relation_target_role_counts(
            relation_counts,
            perspective,
        )
        for role in range(RELATION_ROLE_COUNT):
            for target_piece_type in RELATION_TARGET_PIECE_TYPES:
                target_index = RELATION_TARGET_INDEX[
                    target_piece_type
                ]
                count = target_counts[
                    role * RELATION_TARGET_COUNT + target_index
                ]
                feature_id = relation_feature_index(
                    perspective,
                    role,
                    count,
                    target_piece_type,
                )
                if feature_id >= 0:
                    features.append(feature_id)
    return tuple(features)


def affected_relation_squares(
    position: Position,
    changed_squares: Tuple[int, ...],
) -> Tuple[int, ...]:
    affected = {square for square in changed_squares if square >= 0}
    for changed_square in tuple(affected):
        for ray in RAYS[changed_square]:
            occupied_seen = 0
            for target_square in ray:
                piece = position.piece_at(target_square)
                if piece is None:
                    continue
                if _relation_key_piece(piece):
                    affected.add(target_square)
                occupied_seen += 1
                if occupied_seen >= 2:
                    break
        for color in PERSPECTIVES:
            horses = (
                position.pieces[color * PIECES_PER_SIDE + HORSE]
                & HORSE_RELATION_SOURCE_MASKS[changed_square]
            )
            affected.update(iter_bits(horses))
    return tuple(sorted(affected))


def update_relation_accumulators(
    accumulators: np.ndarray,
    feature_weights: np.ndarray,
    old_counts: Tuple[int, ...],
    new_counts: Tuple[int, ...],
    relation_features: Optional[int] = None,
) -> None:
    if relation_features is None:
        relation_features = (
            RELATION_WITH_TARGET_FEATURES_PER_PERSPECTIVE
            if len(old_counts) == RELATION_ROLE_COUNT * RELATION_TARGET_COUNT
            else RELATION_AGGREGATE_FEATURES
        )
    _validate_relation_features(relation_features)
    if not relation_features:
        return
    expected_width = relation_count_width(relation_features)
    if len(old_counts) != expected_width or len(new_counts) != expected_width:
        raise ValueError("relation count layout does not match features")

    def adjust(
        perspective: int,
        role: int,
        old_count: int,
        new_count: int,
        target_piece_type: Optional[int] = None,
    ) -> None:
        old_level = min(old_count, RELATION_COUNT_LEVELS)
        new_level = min(new_count, RELATION_COUNT_LEVELS)
        if old_level == new_level:
            return
        old_index = relation_feature_index(
            perspective,
            role,
            old_count,
            target_piece_type,
        )
        new_index = relation_feature_index(
            perspective,
            role,
            new_count,
            target_piece_type,
        )
        if old_index < 0:
            accumulators[perspective] += feature_weights[new_index]
        elif new_index < 0:
            accumulators[perspective] -= feature_weights[old_index]
        else:
            accumulators[perspective] += (
                feature_weights[new_index]
                - feature_weights[old_index]
            )

    for perspective in PERSPECTIVES:
        old_roles = relation_role_counts(old_counts, perspective)
        new_roles = relation_role_counts(new_counts, perspective)
        for role in range(RELATION_ROLE_COUNT):
            adjust(
                perspective,
                role,
                old_roles[role],
                new_roles[role],
            )
        if (
            relation_features
            == RELATION_WITH_TARGET_FEATURES_PER_PERSPECTIVE
        ):
            old_targets = relation_target_role_counts(
                old_counts,
                perspective,
            )
            new_targets = relation_target_role_counts(
                new_counts,
                perspective,
            )
            for role in range(RELATION_ROLE_COUNT):
                for target_piece_type in RELATION_TARGET_PIECE_TYPES:
                    target_index = RELATION_TARGET_INDEX[
                        target_piece_type
                    ]
                    offset = role * RELATION_TARGET_COUNT + target_index
                    adjust(
                        perspective,
                        role,
                        old_targets[offset],
                        new_targets[offset],
                        target_piece_type,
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


FEATURE_INDICES = _feature_indices(FEATURE_VERSION)


def piece_feature_indices(
    piece: int,
    square_index: int,
    feature_version: int = FEATURE_VERSION,
) -> Tuple[int, int]:
    return (
        feature_index(
            piece,
            square_index,
            perspective=RED,
            feature_version=feature_version,
        ),
        feature_index(
            piece,
            square_index,
            perspective=BLACK,
            feature_version=feature_version,
        ),
    )


def active_features(
    position: Position,
    perspective: int,
    feature_version: int = FEATURE_VERSION,
    relation_features: int = 0,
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
            feature_id = feature_index(
                piece,
                square_index,
                perspective,
                mirrored,
                feature_version,
            )
            if feature_id >= 0:
                features.append(feature_id)
    features.extend(
        active_relation_features(
            position,
            perspective,
            relation_features,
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
    feature_version: int = FEATURE_VERSION,
) -> None:
    mirror_code = (
        (1 if mirrored[RED] else 0)
        | (2 if mirrored[BLACK] else 0)
    )
    red_index, black_index = FEATURE_INDICES[mirror_code][piece][
        square_index
    ]
    if red_index >= 0:
        if direction > 0.0:
            accumulators[0] += feature_weights[red_index]
        else:
            accumulators[0] -= feature_weights[red_index]
    if black_index >= 0:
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
    relation_rows = feature_weights.shape[0] - COMPACT_FEATURES_PER_PERSPECTIVE
    try:
        _validate_relation_features(relation_rows)
    except ValueError as exc:
        raise ValueError("invalid feature weight row count") from exc
    indices = FEATURE_INDICES[mirror_code]
    for piece, mask in enumerate(position.pieces):
        for square_index in iter_bits(mask):
            red_index, black_index = indices[piece][square_index]
            if red_index >= 0:
                accumulators[0] += feature_weights[red_index]
            if black_index >= 0:
                accumulators[1] += feature_weights[black_index]
    if relation_rows:
        update_relation_accumulators(
            accumulators,
            feature_weights,
            (0,) * relation_count_width(relation_rows),
            global_relation_counts_bitboard(position, relation_rows),
            relation_rows,
        )
    return accumulators
