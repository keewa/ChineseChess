from __future__ import annotations

import argparse
import sys
import time
from typing import Optional, Sequence

from chinese_chess.core.evaluation import BASELINE_EVALUATOR
from chinese_chess.core.position import Move, Position, START_FEN
from .policy import DEFAULT_TRANSPOSITION_SIZE_POLICY
from .results import *
from .searcher import Searcher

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
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="number of search threads",
    )
    parser.add_argument(
        "--share-transposition",
        action="store_true",
        help="allow worker threads to read one another's transposition tables",
    )
    parser.add_argument(
        "--table-size-log",
        type=int,
        help="override the active transposition table size as a base-2 exponent",
    )
    parser.add_argument(
        "--table-capacity-log",
        type=int,
        help="allocated transposition table size as a base-2 exponent",
    )
    return parser

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        position = Position.from_fen(args.fen)
        capacity_size_log = args.table_capacity_log
        if capacity_size_log is None:
            capacity_size_log = (
                args.table_size_log
                if args.table_size_log is not None
                else DEEP_TRANSPOSITION_SIZE_LOG
            )
        active_size_log = args.table_size_log
        if active_size_log is None:
            active_size_log = DEFAULT_TRANSPOSITION_SIZE_POLICY.select(
                args.depth,
                None,
                capacity_size_log,
            )
        started = time.perf_counter()
        searcher = Searcher(
            evaluator=BASELINE_EVALUATOR,
            backend=args.backend,
            transposition_size_log=capacity_size_log,
            threads=args.threads,
            share_transposition=args.share_transposition,
        )
        result = searcher.search(
            position,
            args.depth,
            mate_policy=args.mate_policy,
            active_transposition_size_log=active_size_log,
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

