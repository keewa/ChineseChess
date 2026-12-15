from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from ..evaluation import EvaluationContext
from ..position import Move, Position
from .features import full_accumulators, update_piece
from .model import NNUEModel

NNUE_SCORE_LIMIT = 30_000


class _NNUEContext:
    def __init__(self, model: NNUEModel, position: Position) -> None:
        self.model = model
        self.root_accumulators = full_accumulators(
            model.feature_weights,
            position,
        )
        self.accumulators = self.root_accumulators.copy()
        self.history: List[Tuple[Move, Optional[int]]] = []

    def score_for_side(self, position: Position) -> int:
        score = int(round(self.model.score(self.accumulators, position.side)))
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
    ) -> None:
        update_piece(
            self.accumulators,
            self.model.feature_weights,
            piece,
            square_index,
            direction,
        )

    def push(self, move: Move, captured: Optional[int]) -> None:
        if captured is not None:
            self._change_piece(captured, move.to_square, -1.0)
        self._change_piece(move.piece, move.from_square, -1.0)
        self._change_piece(move.piece, move.to_square, 1.0)
        self.history.append((move, captured))

    def pop(self) -> None:
        move, captured = self.history.pop()
        self._change_piece(move.piece, move.to_square, -1.0)
        self._change_piece(move.piece, move.from_square, 1.0)
        if captured is not None:
            self._change_piece(captured, move.to_square, 1.0)
        if not self.history:
            self.accumulators[...] = self.root_accumulators


class NNUEEvaluator:
    stateful = True

    def __init__(self, model: NNUEModel) -> None:
        self.model = model.freeze()
        self.identifier = "nnue_f1_{}".format(self.model.fingerprint[:16])

    def new_context(self, position: Position) -> EvaluationContext:
        return _NNUEContext(self.model, position)
