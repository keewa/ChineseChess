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
TERMINAL_RULE_DRAW = "rule_draw"


def classify_terminal(
    position: Position,
    rule_history: RuleHistory,
    variation: Sequence[Move],
    score: int,
    *,
    natural_limit_enabled: bool = True,
    allow_rule_draw: bool = False,
) -> Optional[str]:
    mate_result = mate_distance(score) is not None
    if not variation or (not mate_result and not allow_rule_draw):
        return None
    board = Position.from_fen(position.fen())
    history = rule_history.copy()
    for move in variation:
        captured = board.piece_at(move.to_square)
        board.push(move)
        history.record_move(board, move, captured)
    if not board.legal_moves():
        if mate_result:
            if board.is_in_check(board.side):
                return TERMINAL_CHECKMATE
            return TERMINAL_STALEMATE
        return None
    decision = judge_simplified_rules(
        board,
        history,
        GAME_REPETITION_LIMIT,
        natural_limit_enabled=natural_limit_enabled,
    )
    if decision is not None:
        if allow_rule_draw and decision.is_draw:
            return TERMINAL_RULE_DRAW
        if mate_result and not decision.is_draw:
            return TERMINAL_VIOLATION
    return None
