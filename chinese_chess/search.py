from __future__ import annotations

import argparse
import sys
import time
from typing import Callable, List, NamedTuple, Optional, Sequence, Tuple

from .evaluation import evaluate_for_side
from .position import Move, Position, START_FEN

MATE_SCORE = 1_000_000
INFINITY = 2_000_000
STOP_CHECK_INTERVAL = 256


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


class _SearchStopped(Exception):
    pass


class _Search:
    def __init__(
        self,
        deadline: Optional[float] = None,
        stop_requested: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.nodes = 0
        self.deadline = deadline
        self.stop_requested = stop_requested

    def should_stop(self) -> bool:
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            return True
        return bool(self.stop_requested and self.stop_requested())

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
        if self.nodes % STOP_CHECK_INTERVAL == 0 and self.should_stop():
            raise _SearchStopped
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
            try:
                child_score, child_variation = self.negamax(
                    position,
                    depth - 1,
                    -beta,
                    -alpha,
                    ply + 1,
                )
            finally:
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


def search(
    position: Position,
    max_depth: int = 3,
    deadline: Optional[float] = None,
    stop_requested: Optional[Callable[[], bool]] = None,
    on_iteration: Optional[Callable[[IterationInfo], None]] = None,
) -> SearchResult:
    if max_depth < 1:
        raise ValueError("max depth must be at least 1")

    root_moves = position.legal_moves()
    if not root_moves:
        return SearchResult(None, -MATE_SCORE, 0, 0, (), ())

    searcher = _Search(deadline, stop_requested)
    iterations: List[IterationInfo] = []
    previous_best: Optional[Move] = None
    fallback = root_moves[0]
    last_score = evaluate_for_side(position)
    last_variation: Tuple[Move, ...] = (fallback,)

    for depth in range(1, max_depth + 1):
        if searcher.should_stop():
            break
        nodes_before = searcher.nodes
        try:
            score, variation = searcher.negamax(
                position,
                depth,
                -INFINITY,
                INFINITY,
                0,
                previous_best,
            )
        except _SearchStopped:
            break
        last_score = score
        last_variation = variation
        if last_variation:
            previous_best = last_variation[0]
        info = IterationInfo(
            depth,
            last_score,
            searcher.nodes - nodes_before,
            last_variation,
        )
        iterations.append(info)
        if on_iteration is not None:
            on_iteration(info)

    return SearchResult(
        last_variation[0] if last_variation else None,
        last_score,
        len(iterations),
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
