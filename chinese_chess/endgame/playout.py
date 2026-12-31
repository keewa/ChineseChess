from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence

from chinese_chess.core.layout import RED
from chinese_chess.core.position import Position
from chinese_chess.core.rules import (
    GAME_REPETITION_LIMIT,
    NO_LEGAL_MOVES,
    RuleHistory,
    judge_simplified_rules,
)
from ..search import search
from .corpus import load_corpus
from .suite import ENDGAME_CASES, EndgameCase


MAX_PLIES_LIMIT = 400


class PlayResult(NamedTuple):
    case: str
    expected: str
    winner: Optional[str]
    reason: str
    plies: int
    moves: Sequence[str]

    @property
    def passed(self) -> bool:
        if self.expected == "draw":
            return self.winner is None
        return self.winner == self.expected


def play_case(
    case: EndgameCase,
    depth: int,
    backend: Optional[str] = None,
    max_plies: int = MAX_PLIES_LIMIT,
) -> PlayResult:
    position = Position.from_fen(case.fen)
    history = RuleHistory(position)
    moves: List[str] = []
    winner: Optional[str] = None
    reason = "max_plies"
    for _ in range(max_plies):
        if not position.legal_moves():
            winner = "black" if position.side == RED else "red"
            reason = NO_LEGAL_MOVES
            break
        result = search(
            position,
            depth,
            backend=backend,
            rule_history=history,
        )
        move = result.best_move
        if move is None:
            winner = "black" if position.side == RED else "red"
            reason = NO_LEGAL_MOVES
            break
        captured = position.piece_at(move.to_square)
        position.push(move)
        history.record_move(position, move, captured)
        moves.append(move.coordinate())
        decision = judge_simplified_rules(
            position,
            history,
            GAME_REPETITION_LIMIT,
        )
        if decision is not None:
            reason = decision.reason
            if decision.loser is None:
                winner = None
            else:
                winner = "black" if decision.loser == RED else "red"
            break
    return PlayResult(case.name, case.expected, winner, reason, len(moves), moves)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chinese chess endgame playout")
    parser.add_argument(
        "--depth",
        type=int,
        default=8,
        help="fixed search depth for every move",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "python", "native"),
        default=None,
        help="search implementation",
    )
    parser.add_argument(
        "--max-plies",
        type=int,
        default=MAX_PLIES_LIMIT,
        help="stop a playout after this many plies",
    )
    parser.add_argument(
        "--moves",
        action="store_true",
        help="print the full move sequence of each playout",
    )
    parser.add_argument(
        "--case",
        choices=[case.name for case in ENDGAME_CASES],
        help="run only one named case",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        help="改用有出处的残局书谱清单",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.depth < 1:
        raise SystemExit("depth must be at least 1")
    if args.max_plies < 1:
        raise SystemExit("max plies must be at least 1")
    if args.corpus is not None:
        if args.case is not None:
            raise SystemExit("--corpus and --case cannot be combined")
        corpus = load_corpus(args.corpus)
        cases = [
            EndgameCase(
                case.title,
                corpus.identifier,
                case.initial_fen,
                case.book_result,
            )
            for case in corpus.cases
        ]
    else:
        cases = [
            case
            for case in ENDGAME_CASES
            if args.case is None or case.name == args.case
        ]
    passed = 0
    failed: List[str] = []
    print("depth {} max_plies {}".format(args.depth, args.max_plies))
    for case in cases:
        started = time.perf_counter()
        result = play_case(
            case,
            args.depth,
            backend=args.backend,
            max_plies=args.max_plies,
        )
        elapsed = time.perf_counter() - started
        outcome = result.winner if result.winner is not None else "draw"
        status = "pass" if result.passed else "fail"
        if result.passed:
            passed += 1
        else:
            failed.append(case.name)
        print(
            "{} expected {} outcome {} reason {} plies {} time {:.2f} s {}".format(
                case.name,
                case.expected,
                outcome,
                result.reason,
                result.plies,
                elapsed,
                status,
            )
        )
        if args.moves:
            print("  " + " ".join(result.moves))
    print(
        "summary cases {} passed {} failed {}".format(
            len(cases),
            passed,
            len(failed),
        )
    )
    if failed:
        print("failed " + " ".join(failed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
