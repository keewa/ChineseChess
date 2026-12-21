from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from ..evaluation import EvaluationContext
from ..position import Move, Position
from .features import (
    PERSPECTIVES,
    conditioning_values,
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
        if new_mirrored != old_mirrored:
            snapshot = self.accumulators.copy()
            self.mirrored = new_mirrored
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
        self.history.append(
            (move, captured, snapshot, old_mirrored)
        )

    def pop(self) -> None:
        move, captured, snapshot, old_mirrored = self.history.pop()
        if snapshot is not None:
            self.accumulators[...] = snapshot
            self.mirrored = old_mirrored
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
        if not self.history:
            self.accumulators[...] = self.root_accumulators
            self.mirrored = self.root_mirrored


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
