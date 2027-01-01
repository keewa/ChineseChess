from __future__ import annotations

import argparse
import sys
import time
from typing import List, Optional, Sequence, Tuple

from chinese_chess.core.position import Move, Position, START_FEN


def perft(position: Position, depth: int) -> int:
    if depth < 0:
        raise ValueError("depth must be non-negative")
    if depth == 0:
        return 1
    if depth == 1:
        return len(position.legal_moves())

    nodes = 0
    for move in position.legal_moves():
        undo = position.push(move)
        nodes += perft(position, depth - 1)
        position.pop(undo)
    return nodes


def perft_divide(position: Position, depth: int) -> List[Tuple[Move, int]]:
    if depth < 1:
        raise ValueError("divide depth must be at least 1")
    results = []
    for move in position.legal_moves():
        undo = position.push(move)
        results.append((move, perft(position, depth - 1)))
        position.pop(undo)
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chinese chess perft")
    parser.add_argument("--fen", default=START_FEN, help="position in FEN")
    parser.add_argument("--depth", type=int, default=4, help="search depth")
    parser.add_argument(
        "--divide",
        action="store_true",
        help="show node count for every root move",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        position = Position.from_fen(args.fen)
        started = time.perf_counter()
        if args.divide:
            results = perft_divide(position, args.depth)
            for move, nodes in results:
                print("{}: {}".format(move.coordinate(), nodes))
            total = sum(nodes for _, nodes in results)
        else:
            total = perft(position, args.depth)
    except ValueError as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 2

    elapsed = time.perf_counter() - started
    print("perft({}) = {}".format(args.depth, total))
    print("time: {:.3f} s".format(elapsed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
