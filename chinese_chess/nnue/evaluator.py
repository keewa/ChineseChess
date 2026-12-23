from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from ..evaluation import EvaluationContext
from ..position import Move, Position
from .features import (
    PERSPECTIVES,
    RELATION_PIECE_TYPES,
    RELATION_WITH_WEAK_FEATURES_PER_PERSPECTIVE,
    affected_relation_squares,
    conditioning_values,
    full_accumulators,
    perspective_is_mirrored,
    relation_source_counts,
    relation_source_map,
    update_piece,
    update_relation_accumulators,
)
from .model import NNUEModel

NNUE_SCORE_LIMIT = 30_000


class _NNUEContext:
    def __init__(self, model: NNUEModel, position: Position) -> None:
        self.model = model
        self.position = position
        self.feature_version = model.feature_version
        self.root_mirrored = tuple(
            perspective_is_mirrored(
                position,
                perspective,
                self.feature_version,
            )
            for perspective in PERSPECTIVES
        )
        self.mirrored = self.root_mirrored
        self.root_accumulators = full_accumulators(
            model.feature_weights,
            position,
            self.feature_version,
        )
        self.accumulators = self.root_accumulators.copy()
        self.root_relation_counts = None
        self.root_relation_sources = None
        self.relation_counts = None
        self.relation_sources = None
        if (
            model.relation_features
            and model.relation_features
            != RELATION_WITH_WEAK_FEATURES_PER_PERSPECTIVE
        ):
            self.root_relation_sources = relation_source_map(position)
            counts = [0, 0, 0, 0]
            for _, contribution in self.root_relation_sources.values():
                for index in range(4):
                    counts[index] += contribution[index]
            self.root_relation_counts = tuple(counts)
            self.relation_counts = self.root_relation_counts
            self.relation_sources = self.root_relation_sources.copy()
        self.history: List[
            Tuple[
                Move,
                Optional[int],
                Optional[np.ndarray],
                Tuple[bool, bool],
                Optional[Tuple[Tuple[int, int, int, int], dict]],
                Optional[
                    Tuple[
                        Tuple[int, int, int, int],
                        Tuple[
                            Tuple[
                                int,
                                Optional[Tuple[int, Tuple[int, ...]]],
                                Optional[Tuple[int, Tuple[int, ...]]],
                            ],
                            ...,
                        ],
                    ]
                ],
            ]
        ] = []

    def score_for_side(self, position: Position) -> int:
        score = int(
            round(
                self.model.score(
                    self.accumulators,
                    position.side,
                    conditioning_values(
                        position,
                        position.side,
                        self.feature_version,
                    ),
                )
            )
        )
        if score > NNUE_SCORE_LIMIT:
            return NNUE_SCORE_LIMIT
        if score < -NNUE_SCORE_LIMIT:
            return -NNUE_SCORE_LIMIT
        return score

    def _change_piece(
        self,
        piece: int,
        square_index: int,
        direction: float,
        mirrored: Tuple[bool, bool],
    ) -> None:
        update_piece(
            self.accumulators,
            self.model.feature_weights,
            piece,
            square_index,
            direction,
            mirrored,
            self.feature_version,
        )

    def push(self, move: Move, captured: Optional[int]) -> None:
        if (
            self.model.relation_features
            == RELATION_WITH_WEAK_FEATURES_PER_PERSPECTIVE
        ):
            old_mirrored = self.mirrored
            snapshot = self.accumulators.copy()
            self.mirrored = tuple(
                perspective_is_mirrored(
                    self.position,
                    perspective,
                    self.feature_version,
                )
                for perspective in PERSPECTIVES
            )
            self.accumulators[...] = full_accumulators(
                self.model.feature_weights,
                self.position,
                self.feature_version,
            )
            self.history.append(
                (
                    move,
                    captured,
                    snapshot,
                    old_mirrored,
                    None,
                    None,
                )
            )
            return
        old_mirrored = self.mirrored
        new_mirrored = tuple(
            perspective_is_mirrored(
                self.position,
                perspective,
                self.feature_version,
            )
            for perspective in PERSPECTIVES
        )
        snapshot = None
        relation_snapshot = None
        relation_record = None
        if new_mirrored != old_mirrored:
            snapshot = self.accumulators.copy()
            self.mirrored = new_mirrored
            self.accumulators[...] = full_accumulators(
                self.model.feature_weights,
                self.position,
                self.feature_version,
            )
            if self.relation_counts is not None:
                relation_snapshot = (
                    self.relation_counts,
                    self.relation_sources.copy(),
                )
                sources = relation_source_map(self.position)
                counts = [0, 0, 0, 0]
                for _, contribution in sources.values():
                    for index in range(4):
                        counts[index] += contribution[index]
                self.relation_counts = tuple(counts)
                self.relation_sources = sources
        else:
            if captured is not None:
                self._change_piece(
                    captured,
                    move.to_square,
                    -1.0,
                    self.mirrored,
                )
            self._change_piece(
                move.piece,
                move.from_square,
                -1.0,
                self.mirrored,
            )
            self._change_piece(
                move.piece,
                move.to_square,
                1.0,
                self.mirrored,
            )
            if self.relation_counts is not None:
                old_counts = self.relation_counts
                old_subtotal = [0, 0, 0, 0]
                new_subtotal = [0, 0, 0, 0]
                changes = []
                affected = affected_relation_squares(
                    self.position,
                    (move.from_square, move.to_square),
                )
                for square_index in affected:
                    old_entry = self.relation_sources.get(square_index)
                    piece = self.position.piece_at(square_index)
                    new_entry = None
                    if (
                        piece is not None
                        and piece % 7 in RELATION_PIECE_TYPES
                    ):
                        new_entry = (
                            piece,
                            relation_source_counts(
                                self.position,
                                piece,
                                square_index,
                            ),
                        )
                    if old_entry is not None:
                        for index in range(4):
                            old_subtotal[index] += old_entry[1][index]
                    if new_entry is not None:
                        for index in range(4):
                            new_subtotal[index] += new_entry[1][index]
                    if old_entry != new_entry:
                        changes.append(
                            (square_index, old_entry, new_entry)
                        )
                new_counts = tuple(
                    old_counts[index]
                    + new_subtotal[index]
                    - old_subtotal[index]
                    for index in range(4)
                )
                update_relation_accumulators(
                    self.accumulators,
                    self.model.feature_weights,
                    old_counts,
                    new_counts,
                )
                self.relation_counts = new_counts
                for square_index, old_entry, new_entry in changes:
                    if new_entry is None:
                        self.relation_sources.pop(square_index, None)
                    else:
                        self.relation_sources[square_index] = new_entry
                relation_record = (old_counts, tuple(changes))
        self.history.append(
            (
                move,
                captured,
                snapshot,
                old_mirrored,
                relation_snapshot,
                relation_record,
            )
        )

    def pop(self) -> None:
        (
            move,
            captured,
            snapshot,
            old_mirrored,
            relation_snapshot,
            relation_record,
        ) = self.history.pop()
        if snapshot is not None:
            self.accumulators[...] = snapshot
            self.mirrored = old_mirrored
            if relation_snapshot is not None:
                (
                    self.relation_counts,
                    self.relation_sources,
                ) = relation_snapshot
        else:
            self._change_piece(
                move.piece,
                move.to_square,
                -1.0,
                self.mirrored,
            )
            self._change_piece(
                move.piece,
                move.from_square,
                1.0,
                self.mirrored,
            )
            if captured is not None:
                self._change_piece(
                    captured,
                    move.to_square,
                    1.0,
                    self.mirrored,
                )
            if relation_record is not None:
                old_counts, changes = relation_record
                update_relation_accumulators(
                    self.accumulators,
                    self.model.feature_weights,
                    self.relation_counts,
                    old_counts,
                )
                self.relation_counts = old_counts
                for square_index, old_entry, _ in changes:
                    if old_entry is None:
                        self.relation_sources.pop(square_index, None)
                    else:
                        self.relation_sources[square_index] = old_entry
        if not self.history:
            self.accumulators[...] = self.root_accumulators
            self.mirrored = self.root_mirrored
            if self.root_relation_counts is not None:
                self.relation_counts = self.root_relation_counts
                self.relation_sources = self.root_relation_sources.copy()


class NNUEEvaluator:
    stateful = True

    def __init__(self, model: NNUEModel) -> None:
        self.model = model.freeze()
        self.identifier = "nnue_f{}_r{}_{}".format(
            self.model.feature_version,
            self.model.relation_features,
            self.model.fingerprint[:16],
        )

    def new_context(self, position: Position) -> EvaluationContext:
        return _NNUEContext(self.model, position)
