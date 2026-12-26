from __future__ import annotations

import argparse
import sys
import time
from typing import Optional, Sequence

from chinese_chess.core.evaluation import BASELINE_EVALUATOR
from chinese_chess.core.position import Move, Position, START_FEN
from .results import *
from .searcher import Searcher, search

def _variation_text(variation: Sequence[Move]) -> str:
    return " ".join(move.coordinate() for move in variation)

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chinese chess search")
    parser.add_argument("--fen", default=START_FEN, help="position in FEN")
    parser.add_argument("--depth", type=int, default=3, help="maximum depth")
    parser.add_argument(
        "--backend",
        choices=("auto", "python", "native"),
        default=None,
        help="search implementation",
    )
    parser.add_argument(
        "--mate-policy",
        choices=MATE_POLICIES,
        default=MATE_POLICY_SHORTEST,
        help="stop at the first decisive result or keep seeking a shorter one",
    )
    return parser

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        position = Position.from_fen(args.fen)
        started = time.perf_counter()
        result = search(
            position,
            args.depth,
            backend=args.backend,
            mate_policy=args.mate_policy,
        )
    except ValueError as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 2

    for info in result.iterations:
        print(
            "info depth {} score {} nodes {} pv {}".format(
                info.depth,
                info.score,
                info.nodes,
                _variation_text(info.principal_variation),
            )
        )
    if result.best_move is None:
        print("bestmove none")
    else:
        print("bestmove {}".format(result.best_move.coordinate()))
    print("time: {:.3f} s".format(time.perf_counter() - started))
    return 0

