from __future__ import annotations

import argparse
import sys
import time
from typing import List, NamedTuple, Optional, Sequence, Tuple

from .evaluation import evaluate_for_side
from .layout import RED
from .position import Move, Position, START_FEN

MATE_SCORE = 1_000_000
INFINITY = 2_000_000


class IterationInfo(NamedTuple):
    depth: int
    score: int
    nodes: int
    principal_variation: Tuple[Move, ...]


class SearchResult(NamedTuple):
    best_move: Optional[Move]
    score: int
    depth: int
    nodes: int
    principal_variation: Tuple[Move, ...]
    iterations: Tuple[IterationInfo, ...]


class _Search:
    def __init__(self) -> None:
        self.nodes = 0

    def negamax(
        self,
        position: Position,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        root_best: Optional[Move] = None,
    ) -> Tuple[int, Tuple[Move, ...]]:
        self.nodes += 1
        if depth == 0:
            return evaluate_for_side(position), ()

        moves = position.legal_moves()
        if not moves:
            return -MATE_SCORE + ply, ()

        if root_best in moves:
            moves.remove(root_best)
            moves.insert(0, root_best)

        best_score = -INFINITY
        best_variation: Tuple[Move, ...] = ()
        for move in moves:
            undo = position.push(move)
            child_score, child_variation = self.negamax(
                position,
                depth - 1,
                -beta,
                -alpha,
                ply + 1,
            )
            position.pop(undo)

            score = -child_score
            if score > best_score:
                best_score = score
                best_variation = (move,) + child_variation
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break

        return best_score, best_variation


def search(position: Position, max_depth: int = 3) -> SearchResult:
    if max_depth < 1:
        raise ValueError("max depth must be at least 1")

    searcher = _Search()
    iterations: List[IterationInfo] = []
    previous_best: Optional[Move] = None
    last_score = 0
    last_variation: Tuple[Move, ...] = ()

    for depth in range(1, max_depth + 1):
        nodes_before = searcher.nodes
        last_score, last_variation = searcher.negamax(
            position,
            depth,
            -INFINITY,
            INFINITY,
            0,
            previous_best,
        )
        if last_variation:
            previous_best = last_variation[0]
        iterations.append(
            IterationInfo(
                depth,
                last_score,
                searcher.nodes - nodes_before,
                last_variation,
            )
        )

    return SearchResult(
        last_variation[0] if last_variation else None,
        last_score,
        max_depth,
        searcher.nodes,
        last_variation,
        tuple(iterations),
    )


def _variation_text(variation: Sequence[Move]) -> str:
    return " ".join(move.coordinate() for move in variation)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chinese chess search")
    parser.add_argument("--fen", default=START_FEN, help="position in FEN")
    parser.add_argument("--depth", type=int, default=3, help="maximum depth")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        position = Position.from_fen(args.fen)
        started = time.perf_counter()
        result = search(position, args.depth)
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


if __name__ == "__main__":
    raise SystemExit(main())
