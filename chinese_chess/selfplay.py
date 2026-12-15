from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from typing import List, Optional, Sequence, Tuple

from .layout import RED
from .position import Move, Position, START_FEN
from .rules import (
    GAME_REPETITION_LIMIT,
    NO_LEGAL_MOVES,
    RULESET_SIMPLIFIED,
    RuleDecision,
    RuleHistory,
    judge_simplified_rules,
)
from .search import search


class GameRecord:
    __slots__ = (
        "moves",
        "winner",
        "reason",
        "ruleset",
        "formal_data_eligible",
    )

    def __init__(
        self,
        moves: Sequence[str],
        winner: Optional[int],
        reason: str,
        ruleset: str,
        formal_data_eligible: bool,
    ) -> None:
        self.moves = tuple(moves)
        self.winner = winner
        self.reason = reason
        self.ruleset = ruleset
        self.formal_data_eligible = formal_data_eligible

    def as_dict(self) -> dict:
        return {
            "moves": list(self.moves),
            "winner": self.winner,
            "reason": self.reason,
            "ruleset": self.ruleset,
            "formal_data_eligible": self.formal_data_eligible,
        }


def _apply_move(
    position: Position,
    history: RuleHistory,
    move: Move,
) -> None:
    captured = position.piece_at(move.to_square)
    position.push(move)
    history.record_move(position, move, captured)


def _record_decision(
    position: Position,
    history: RuleHistory,
    decision: RuleDecision,
) -> GameRecord:
    reason = decision.reason
    if reason == NO_LEGAL_MOVES:
        winner = decision.loser ^ 1
        formal = True
    else:
        winner = None if decision.loser is None else decision.loser ^ 1
        formal = False
    return GameRecord(
        history.entries_to_coordinates(),
        winner,
        reason,
        RULESET_SIMPLIFIED,
        formal,
    )


def play_game(
    depth: int,
    max_plies: int = 300,
) -> GameRecord:
    if depth < 1:
        raise ValueError("depth must be at least 1")
    if max_plies < 1:
        raise ValueError("max plies must be at least 1")

    position = Position.from_fen(START_FEN)
    history = RuleHistory(position)
    while len(history) < max_plies:
        legal_moves = position.legal_moves()
        if not legal_moves:
            return _record_decision(
                position,
                history,
                RuleDecision(NO_LEGAL_MOVES, position.side),
            )
        result = search(position, depth, rule_history=history)
        if result.best_move is None:
            return _record_decision(
                position,
                history,
                RuleDecision(NO_LEGAL_MOVES, position.side),
            )
        if result.best_move not in legal_moves:
            raise RuntimeError("search returned an illegal self-play move")
        _apply_move(position, history, result.best_move)
        decision = judge_simplified_rules(
            position,
            history,
            GAME_REPETITION_LIMIT,
        )
        if decision is not None:
            return _record_decision(position, history, decision)

    return GameRecord(
        history.entries_to_coordinates(),
        None,
        "ply_limit",
        RULESET_SIMPLIFIED,
        False,
    )


def summarize(records: Sequence[GameRecord]) -> dict:
    reasons = Counter(record.reason for record in records)
    winners = Counter(
        "draw"
        if record.winner is None
        else "red"
        if record.winner == RED
        else "black"
        for record in records
    )
    return {
        "games": len(records),
        "formal_data_eligible": sum(
            record.formal_data_eligible for record in records
        ),
        "excluded_from_formal_data": sum(
            not record.formal_data_eligible for record in records
        ),
        "reasons": dict(sorted(reasons.items())),
        "results": dict(sorted(winners.items())),
    }


def formal_records(records: Sequence[GameRecord]) -> Tuple[GameRecord, ...]:
    return tuple(
        record for record in records if record.formal_data_eligible
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chinese chess self-play")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--max-plies", type=int, default=300)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.games < 1:
        print("error: games must be at least 1", file=sys.stderr)
        return 2
    try:
        records: List[GameRecord] = [
            play_game(args.depth, args.max_plies)
            for _ in range(args.games)
        ]
    except (RuntimeError, ValueError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 2
    print(json.dumps(summarize(records), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
