from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from ..evaluation import EvaluationContext
from ..position import Move, Position
from .features import (
    PERSPECTIVES,
    conditioning_values,
    feature_bucket,
    full_accumulators,
    perspective_is_mirrored,
    update_piece,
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
        self.root_buckets = tuple(
            feature_bucket(
                position,
                perspective,
                self.feature_version,
            )
            for perspective in PERSPECTIVES
        )
        self.buckets = self.root_buckets
        self.root_accumulators = full_accumulators(
            model.feature_weights,
            position,
            self.feature_version,
        )
        self.accumulators = self.root_accumulators.copy()
        self.history: List[
            Tuple[
                Move,
                Optional[int],
                Optional[np.ndarray],
                Tuple[bool, bool],
                Tuple[int, int],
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
        buckets: Tuple[int, int],
    ) -> None:
        update_piece(
            self.accumulators,
            self.model.feature_weights,
            piece,
            square_index,
            direction,
            mirrored,
            self.feature_version,
            buckets,
        )

    def push(self, move: Move, captured: Optional[int]) -> None:
        old_mirrored = self.mirrored
        old_buckets = self.buckets
        new_mirrored = tuple(
            perspective_is_mirrored(
                self.position,
                perspective,
                self.feature_version,
            )
            for perspective in PERSPECTIVES
        )
        new_buckets = tuple(
            feature_bucket(
                self.position,
                perspective,
                self.feature_version,
            )
            for perspective in PERSPECTIVES
        )
        snapshot = None
        if new_mirrored != old_mirrored or new_buckets != old_buckets:
            snapshot = self.accumulators.copy()
            self.mirrored = new_mirrored
            self.buckets = new_buckets
            self.accumulators[...] = full_accumulators(
                self.model.feature_weights,
                self.position,
                self.feature_version,
            )
        else:
            if captured is not None:
                self._change_piece(
                    captured,
                    move.to_square,
                    -1.0,
                    self.mirrored,
                    self.buckets,
                )
            self._change_piece(
                move.piece,
                move.from_square,
                -1.0,
                self.mirrored,
                self.buckets,
            )
            self._change_piece(
                move.piece,
                move.to_square,
                1.0,
                self.mirrored,
                self.buckets,
            )
        self.history.append(
            (move, captured, snapshot, old_mirrored, old_buckets)
        )

    def pop(self) -> None:
        (
            move,
            captured,
            snapshot,
            old_mirrored,
            old_buckets,
        ) = self.history.pop()
        if snapshot is not None:
            self.accumulators[...] = snapshot
            self.mirrored = old_mirrored
            self.buckets = old_buckets
        else:
            self._change_piece(
                move.piece,
                move.to_square,
                -1.0,
                self.mirrored,
                self.buckets,
            )
            self._change_piece(
                move.piece,
                move.from_square,
                1.0,
                self.mirrored,
                self.buckets,
            )
            if captured is not None:
                self._change_piece(
                    captured,
                    move.to_square,
                    1.0,
                    self.mirrored,
                    self.buckets,
                )
        if not self.history:
            self.accumulators[...] = self.root_accumulators
            self.mirrored = self.root_mirrored
            self.buckets = self.root_buckets


class NNUEEvaluator:
    stateful = True

    def __init__(self, model: NNUEModel) -> None:
        self.model = model.freeze()
        self.identifier = "nnue_f{}_{}".format(
            self.model.feature_version,
            self.model.fingerprint[:16],
        )

    def new_context(self, position: Position) -> EvaluationContext:
        return _NNUEContext(self.model, position)
