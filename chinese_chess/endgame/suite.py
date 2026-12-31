from __future__ import annotations

import argparse
import platform
import time
from typing import List, NamedTuple, Optional, Sequence

from chinese_chess.core.layout import RED
from chinese_chess.core.position import Position
from ..search import SearchResult, search


class EndgameCase(NamedTuple):
    name: str
    category: str
    fen: str
    expected: str


_BASE_CASES = (
    EndgameCase("rook_vs_full_defense", "单车", "2bakab2/9/9/9/R8/9/9/9/9/3K5 w - - 0 1", "draw"),
    EndgameCase("rook_vs_missing_elephant", "单车", "2baka3/9/9/9/R8/9/9/9/9/3K5 w - - 0 1", "red"),
    EndgameCase("rook_vs_missing_advisor", "单车", "2bak1b2/9/9/9/R8/9/9/9/9/3K5 w - - 0 1", "red"),
    EndgameCase("rook_vs_two_advisors", "单车", "3aka3/9/9/9/R8/9/9/9/9/3K5 w - - 0 1", "red"),
    EndgameCase("rook_vs_two_elephants", "单车", "2b1k1b2/9/9/9/R8/9/9/9/9/3K5 w - - 0 1", "red"),
    EndgameCase("rook_vs_single_advisor", "单车", "3ak4/9/9/9/R8/9/9/9/9/3K5 w - - 0 1", "red"),
    EndgameCase("rook_vs_single_elephant", "单车", "2b1k4/9/9/9/R8/9/9/9/9/3K5 w - - 0 1", "red"),
    # 《象棋实用残局》第一集兵类第19局——三高兵胜士象全。
    EndgameCase("three_pawns_with_elephant_vs_full_defense", "兵类", "2ba5/4ak3/9/3P1PP2/6b2/9/9/9/9/2B1K4 w - - 0 1", "red"),
    EndgameCase("two_high_pawns_vs_full_defense", "兵类", "2bakab2/9/3PP4/9/9/9/9/9/9/3K5 w - - 0 1", "draw"),
    EndgameCase("two_high_pawns_vs_two_advisors", "兵类", "3aka3/9/3PP4/9/9/9/9/9/9/3K5 w - - 0 1", "red"),
    EndgameCase("two_high_pawns_vs_two_elephants", "兵类", "2b1k1b2/9/3PP4/9/9/9/9/9/9/3K5 w - - 0 1", "red"),
    EndgameCase("single_high_pawn_vs_single_advisor", "兵类", "3ak4/9/4P4/9/9/9/9/9/9/3K5 w - - 0 1", "draw"),
    EndgameCase("single_high_pawn_tactical_win_vs_single_advisor", "兵类", "5a3/9/3P1k3/9/9/9/9/9/9/3K5 w - - 0 1", "red"),
    EndgameCase("single_low_pawn_vs_bare_king", "兵类", "9/5P3/4k4/9/9/9/9/3K5/9/9 w - - 0 1", "red"),
    EndgameCase("single_bottom_pawn_vs_bare_king", "兵类", "4P4/3k5/9/9/9/9/9/9/4K4/9 w - - 0 1", "draw"),
    EndgameCase("single_pawn_vs_two_advisors", "兵类", "4ka3/4a4/9/4P4/9/9/9/9/9/4K4 w - - 0 1", "draw"),
    EndgameCase("single_pawn_tactical_win_vs_two_advisors", "兵类", "3k5/9/3a1a3/4P4/9/9/9/9/9/3K5 w - - 0 1", "red"),
    EndgameCase("single_pawn_with_advisor_vs_single_advisor", "兵类", "3ak4/9/9/4P4/9/9/9/9/4A4/4K4 w - - 0 1", "draw"),
    EndgameCase("single_pawn_with_advisor_tactical_win_vs_single_advisor", "兵类", "3ak4/9/3P5/9/9/9/9/9/4A4/4K4 w - - 0 1", "red"),
    EndgameCase("single_pawn_with_elephant_vs_single_advisor", "兵类", "3ak4/9/9/4P4/9/9/9/4B4/9/4K4 w - - 0 1", "draw"),
    EndgameCase("single_pawn_with_elephant_tactical_win_vs_single_advisor", "兵类", "3ak4/9/3P5/9/9/9/9/4B4/9/4K4 w - - 0 1", "red"),
    EndgameCase("two_high_pawns_vs_bare_king", "兵类", "4k4/9/2P1P4/9/9/9/9/9/9/4K4 w - - 0 1", "red"),
    EndgameCase("two_bottom_pawns_vs_bare_king", "兵类", "2P1k1P2/9/9/9/9/9/9/9/9/3K5 w - - 0 1", "draw"),
    EndgameCase("two_bottom_pawns_vs_two_advisors", "兵类", "2PakaP2/9/9/9/9/9/9/9/9/3K5 w - - 0 1", "draw"),
    EndgameCase("two_bottom_pawns_vs_two_elephants", "兵类", "2P1k1P2/9/b7b/9/9/9/9/9/9/3K5 w - - 0 1", "draw"),
    EndgameCase("two_low_pawns_tactical_win_vs_two_elephants", "兵类", "2b1k4/3P1P3/4b4/9/9/9/9/9/9/4K4 w - - 0 1", "red"),
    EndgameCase("two_high_pawns_vs_advisor_elephant", "兵类", "3ak4/9/b1P1P4/9/9/9/9/9/9/3K5 w - - 0 1", "draw"),
    EndgameCase("two_high_low_pawns_tactical_win_vs_advisor_elephant", "兵类", "3k5/5P3/b2a1P3/9/9/9/9/9/9/4K4 w - - 0 1", "red"),
    EndgameCase("two_high_pawns_vs_single_horse", "兵类", "3nk4/9/4PP3/9/9/9/9/9/9/4K4 w - - 0 1", "red"),
    EndgameCase("two_high_low_pawns_tactical_win_vs_single_horse", "兵类", "4k4/6P2/4P4/n8/9/9/9/9/9/4K4 w - - 0 1", "red"),
    EndgameCase("two_high_pawns_vs_single_cannon", "兵类", "4k4/4c4/4PP3/9/9/9/9/9/9/4K4 w - - 0 1", "red"),
    EndgameCase("two_high_low_pawns_vs_single_cannon", "兵类", "3k5/P3c4/8P/9/9/9/9/9/9/5K3 w - - 0 1", "draw"),
    EndgameCase("two_high_low_pawns_tactical_win_vs_full_defense", "兵类", "2b1ka3/3Pa4/b8/9/4P4/9/9/9/9/4K4 w - - 0 1", "red"),
    EndgameCase("two_pawns_vs_advisor_elephant", "兵类", "4k4/4a4/4b1P2/3P5/9/9/9/9/9/5K3 w - - 0 1", "draw"),
    EndgameCase("two_pawns_tactical_win_vs_missing_advisor", "兵类", "4k4/2P1a4/4b4/3P5/6b2/9/9/9/9/4K4 w - - 0 1", "red"),
    EndgameCase("two_pawns_tactical_win_vs_missing_elephant", "兵类", "3ak4/4aP3/4b4/5P3/9/9/9/9/9/4K4 w - - 0 1", "red"),
    EndgameCase("two_pawns_tactical_win_vs_two_elephants", "兵类", "9/5k3/b3P4/P8/6b2/9/9/9/9/3K5 w - - 0 1", "red"),
    EndgameCase("two_pawns_tactical_win_vs_advisor_elephant", "兵类", "5a3/4k4/b8/6P2/8P/9/9/9/3K5/9 w - - 0 1", "red"),
    EndgameCase("two_pawns_tactical_win_vs_two_advisors_elephant", "兵类", "2b2a3/3ka4/2P6/9/5P3/9/9/9/5K3/9 w - - 0 1", "red"),
    EndgameCase("two_pawns_tactical_win_vs_advisor_two_elephants", "兵类", "2b1k1b2/4a1P2/9/9/8P/9/9/9/4K4/9 w - - 0 1", "red"),
    EndgameCase("two_pawns_with_advisor_tactical_win_vs_missing_elephant", "兵类", "5a3/4P4/3k1a3/4P4/6b2/9/9/3A5/9/3K5 w - - 0 1", "red"),
    EndgameCase("two_pawns_with_advisor_tactical_win_vs_missing_advisor", "兵类", "5a3/4k4/b2P5/8P/2b6/9/9/5A3/5K3/9 w - - 0 1", "red"),
    EndgameCase("two_pawns_with_elephant_tactical_win_vs_missing_advisor", "兵类", "3k1ab2/9/8b/3P5/P8/6B2/9/9/9/3K5 w - - 0 1", "red"),
    EndgameCase("two_pawns_with_advisor_elephant_tactical_win_vs_full_defense", "兵类", "3k1ab2/8P/3a4b/3P5/9/2B6/9/3K5/9/5A3 w - - 0 1", "red"),
    EndgameCase("two_pawns_with_advisor_elephant_tactical_win_vs_missing_advisor", "兵类", "3k5/9/b3ba3/3P5/8P/9/9/8B/3K5/3A5 w - - 0 1", "red"),
    EndgameCase("two_high_pawns_tactical_win_vs_single_cannon_advisor_elephant", "兵类", "3ak4/4c4/b3PP3/9/9/9/9/9/9/4K4 w - - 0 1", "red"),
)

_PIECE_SWAP = str.maketrans(
    "rnbakcpRNBAKCP",
    "RNBAKCP" + "rnbakcp",
)


def mirror_fen(fen: str) -> str:
    fields = fen.split()
    board = fields[0].split("/")
    mirrored = [row.translate(_PIECE_SWAP) for row in reversed(board)]
    side = "b" if fields[1] == "w" else "w"
    return " ".join(["/".join(mirrored), side] + fields[2:])


def _mirror_expected(expected: str) -> str:
    if expected == "red":
        return "black"
    if expected == "black":
        return "red"
    return expected


def _with_mirrors(cases: Sequence[EndgameCase]) -> tuple:
    result = []
    for case in cases:
        result.append(case)
        result.append(
            EndgameCase(
                case.name + "_black",
                case.category,
                mirror_fen(case.fen),
                _mirror_expected(case.expected),
            )
        )
    return tuple(result)


ENDGAME_CASES = _with_mirrors(_BASE_CASES)


def expected_red_sign(expected: str) -> Optional[int]:
    if expected == "red":
        return 1
    if expected == "black":
        return -1
    return None


def run_cases(
    cases: Sequence[EndgameCase],
    depth: int,
    backend: Optional[str] = None,
) -> List[SearchResult]:
    results = []
    for case in cases:
        position = Position.from_fen(case.fen)
        results.append(search(position, depth, backend=backend))
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chinese chess endgame suite")
    parser.add_argument(
        "--depth",
        type=int,
        default=8,
        help="fixed search depth for every case",
    )
    parser.add_argument(
        "--category",
        choices=tuple(dict.fromkeys(case.category for case in ENDGAME_CASES)),
        help="run only one category",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "python", "native"),
        default=None,
        help="search implementation",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.depth < 1:
        raise SystemExit("depth must be at least 1")
    cases = [
        case
        for case in ENDGAME_CASES
        if args.category is None or case.category == args.category
    ]
    print(
        "interpreter {} {}".format(
            platform.python_implementation(),
            platform.python_version(),
        )
    )
    print("depth {}".format(args.depth))
    matched = 0
    decisive = 0
    for case in cases:
        position = Position.from_fen(case.fen)
        started = time.perf_counter()
        result = search(position, args.depth, backend=args.backend)
        elapsed = time.perf_counter() - started
        red_score = result.score if position.side == RED else -result.score
        sign = expected_red_sign(case.expected)
        status = "info"
        if sign is not None:
            decisive += 1
            matched += 1 if red_score * sign > 0 else 0
            status = "match" if red_score * sign > 0 else "miss"
        best_move = result.best_move.coordinate() if result.best_move else "-"
        print(
            "{} expected {} move {} red_score {} nodes {} time {:.3f} s {}".format(
                case.name,
                case.expected,
                best_move,
                red_score,
                result.nodes,
                elapsed,
                status,
            )
        )
    print("summary cases {} decisive {} matched {}".format(len(cases), decisive, matched))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
