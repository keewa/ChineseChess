from __future__ import annotations

from typing import Optional, Sequence

from chinese_chess.core.position import Move, Position
from chinese_chess.core.rules import (
    GAME_REPETITION_LIMIT,
    RuleHistory,
    judge_simplified_rules,
)

from .results import mate_distance

TERMINAL_CHECKMATE = "mate"
TERMINAL_STALEMATE = "stalemate"
TERMINAL_VIOLATION = "violation"


def classify_terminal(
    position: Position,
    rule_history: RuleHistory,
    variation: Sequence[Move],
    score: int,
    *,
    natural_limit_enabled: bool = True,
) -> Optional[str]:
    if mate_distance(score) is None or not variation:
        return None
    board = Position.from_fen(position.fen())
    history = rule_history.copy()
    for move in variation:
        captured = board.piece_at(move.to_square)
        board.push(move)
        history.record_move(board, move, captured)
    if not board.legal_moves():
        if board.is_in_check(board.side):
            return TERMINAL_CHECKMATE
        return TERMINAL_STALEMATE
    decision = judge_simplified_rules(
        board,
        history,
        GAME_REPETITION_LIMIT,
        natural_limit_enabled=natural_limit_enabled,
    )
    if decision is not None and not decision.is_draw:
        return TERMINAL_VIOLATION
    return None
