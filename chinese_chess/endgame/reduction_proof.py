from __future__ import annotations

import argparse
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Set, Tuple

from chinese_chess.core import layout as L
from chinese_chess.core.evaluation import evaluate_for_side
from chinese_chess.core.position import Position
from chinese_chess.endgame.strategy_card_gen import FelicityOracle
from chinese_chess.endgame.suite import ENDGAME_CASES


# Red moves in the published main line of the sourced book position.
BOOK_RED_MOVES = (
    "d6c6",
    "c6c7",
    "c7c8",
    "c8d8",
    "g6g7",
    "e0f0",
    "f6f7",
    "f7f8",
    "f0e0",
    "g7g8",
    "e0d0",
    "f8e8",
    "d0e0",
    "e0f0",
)


def _squares_from_coordinate(coordinate: str) -> Tuple[int, int]:
    match = re.fullmatch(r"([a-i])(\d+)([a-i])(\d+)", coordinate)
    if match is None:
        raise ValueError("invalid coordinate {}".format(coordinate))
    source_column = ord(match.group(1)) - ord("a")
    target_column = ord(match.group(3)) - ord("a")
    return (
        int(match.group(2)) * 9 + source_column,
        int(match.group(4)) * 9 + target_column,
    )


class PikafishGuide:
    """Use an offline strong engine only to propose red moves."""

    def __init__(
        self,
        executable: Path,
        working_directory: Path,
        width: int,
        depth: int,
        threads: int = 2,
    ) -> None:
        self.width = width
        self.depth = depth
        self.cache: Dict[Tuple[str, int], Tuple[str, ...]] = {}
        self.process = subprocess.Popen(
            [str(executable)],
            cwd=working_directory,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._send("uci")
        self._read_until("uciok")
        self._send("setoption name Threads value {}".format(threads))
        self._send("setoption name Hash value 64")
        self._send("setoption name MultiPV value {}".format(width))
        self._send("isready")
        self._read_until("readyok")

    def _send(self, text: str) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(text + "\n")
        self.process.stdin.flush()

    def _read_until(self, prefix: str) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            if line.startswith(prefix):
                return
        raise RuntimeError("Pikafish exited before {}".format(prefix))

    def moves(self, position: Position) -> Sequence[str]:
        key = (
            position.fen().split()[0],
            position.side,
        )
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        self._send("position fen {}".format(position.fen()))
        self._send("go depth {}".format(self.depth))
        by_depth: Dict[int, Dict[int, str]] = {}
        best = None
        assert self.process.stdout is not None
        for line in self.process.stdout:
            if line.startswith("info depth "):
                match = re.search(r"multipv (\d+) .* pv (\S+)", line)
                depth_match = re.match(r"info depth (\d+)", line)
                if match and depth_match:
                    by_depth.setdefault(int(depth_match.group(1)), {})[
                        int(match.group(1))
                    ] = match.group(2)
            elif line.startswith("bestmove "):
                best = line.split()[1]
                break
        if best is None:
            raise RuntimeError("Pikafish returned no move")
        final = by_depth[max(by_depth)] if by_depth else {1: best}
        result = tuple(final[index] for index in sorted(final))
        if best not in result:
            result = (best,) + result
        self.cache[key] = result
        return result

    def close(self) -> None:
        if self.process.poll() is None:
            self._send("quit")
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()


@dataclass
class SearchStats:
    nodes: int = 0
    leaves: int = 0
    oracle_queries: int = 0
    cache_hits: int = 0
    started: float = 0.0


class ReductionSolver:
    """Find a bounded forcing line into a two-pawn position proved by Felicity."""

    def __init__(
        self,
        oracle: FelicityOracle,
        node_limit: int,
        time_limit: float,
        red_width: int = 0,
        guide: Optional[PikafishGuide] = None,
    ) -> None:
        self.oracle = oracle
        self.node_limit = node_limit
        self.time_limit = time_limit
        self.red_width = red_width
        self.guide = guide
        self.initial_depth = 0
        self.stats = SearchStats()
        self.winning_double: Dict[Tuple[str, int], bool] = {}
        self.memo: Dict[Tuple[Tuple[str, int], int], bool] = {}
        self.active: Set[Tuple[Tuple[str, int], int]] = set()
        self.refutations: Dict[Tuple[str, int], Tuple[str, str]] = {}
        self.strategy: Dict[Tuple[str, int], Tuple[int, int]] = {}
        self.successful_doubles: Dict[Tuple[str, int], Position] = {}

    @staticmethod
    def _key(position: Position) -> Tuple[str, int]:
        board, side, *_ = position.fen().split()
        return board, 0 if side == "w" else 1

    @staticmethod
    def _red_pawns(position: Position) -> int:
        return position.pieces[L.RED * L.PIECES_PER_SIDE + L.PAWN].bit_count()

    def _is_winning_double(self, position: Position) -> bool:
        if self._red_pawns(position) > 2:
            return False
        key = self._key(position)
        cached = self.winning_double.get(key)
        if cached is not None:
            return cached
        probe = self.oracle.probes([position])[0]
        self.stats.oracle_queries += 1
        if self._red_pawns(position) == 0:
            result = False
        elif probe.score >= 10004:
            raise ValueError("Felicity could not score {}".format(position.fen()))
        elif position.side == L.RED:
            result = probe.score > 0
        else:
            result = probe.score < 0
        self.winning_double[key] = result
        return result

    def _children(self, position: Position) -> Sequence[Tuple[Position, str]]:
        children = []
        for move in position.legal_moves():
            child = Position.from_fen(position.fen())
            child.push(move)
            children.append((child, move.coordinate()))
        def red_score(item):
            child, coordinate = item
            score = (
                evaluate_for_side(child)
                if child.side == L.RED
                else -evaluate_for_side(child)
            )
            return (-score if position.side == L.RED else score, coordinate)

        children.sort(key=red_score)
        return children

    def _candidate_children(
        self,
        position: Position,
        remaining: int,
    ) -> Sequence[Tuple[Position, str]]:
        children = self._children(position)
        if position.side == L.RED and self.red_width:
            if self.guide is not None:
                proposed = self.guide.moves(position)
                by_move = {coordinate: child for child, coordinate in children}
                children = [
                    (by_move[coordinate], coordinate)
                    for coordinate in proposed
                    if coordinate in by_move
                ][: self.red_width]
            else:
                ply = self.initial_depth - remaining
                book_index = ply // 2
                if book_index < len(BOOK_RED_MOVES):
                    preferred = BOOK_RED_MOVES[book_index]
                    children = sorted(
                        children,
                        key=lambda item: item[1] != preferred,
                    )
                children = children[: self.red_width]
        return children

    def solve(self, position: Position, remaining: int) -> bool:
        self.stats.nodes += 1
        if self.stats.nodes > self.node_limit:
            raise TimeoutError("node limit")
        if self.stats.started and time.perf_counter() - self.stats.started > self.time_limit:
            raise TimeoutError("time limit")
        if self._red_pawns(position) <= 2:
            self.stats.leaves += 1
            result = self._is_winning_double(position)
            if result:
                self.successful_doubles[self._key(position)] = position
            return result
        moves = position.legal_moves()
        if not moves:
            return position.side == L.BLACK
        if remaining <= 0:
            return False
        state = (self._key(position), remaining)
        cached = self.memo.get(state)
        if cached is not None:
            self.stats.cache_hits += 1
            return cached
        if state in self.active:
            return False
        self.active.add(state)
        try:
            children = self._candidate_children(position, remaining)
            if position.side == L.RED:
                result = False
                for child, coordinate in children:
                    if self.solve(child, remaining - 1):
                        self.strategy[self._key(position)] = (
                            _squares_from_coordinate(coordinate)
                        )
                        result = True
                        break
            else:
                result = True
                for child, coordinate in children:
                    if not self.solve(child, remaining - 1):
                        self.refutations[self._key(position)] = (
                            coordinate,
                            child.fen(),
                        )
                        result = False
                        break
            self.memo[state] = result
            return result
        finally:
            self.active.remove(state)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--felicity", required=True, type=Path)
    parser.add_argument("--oracle-dir", required=True, type=Path)
    parser.add_argument("--max-depth", type=int, default=24)
    parser.add_argument("--nodes", type=int, default=200000)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--red-width", type=int, default=0)
    parser.add_argument("--only-depth", type=int)
    parser.add_argument("--guide", type=Path)
    parser.add_argument("--guide-depth", type=int, default=10)
    parser.add_argument("--output-cards", type=Path)
    parser.add_argument("--fen")
    args = parser.parse_args(argv)
    fen = args.fen or next(
        case.fen for case in ENDGAME_CASES
        if case.name == "three_pawns_with_elephant_vs_full_defense"
    )
    oracle = FelicityOracle(args.felicity, args.oracle_dir)
    guide = None
    if args.guide is not None:
        guide_path = args.guide.resolve()
        guide = PikafishGuide(
            guide_path,
            guide_path.parent,
            args.red_width,
            args.guide_depth,
        )
    depths = (
        (args.only_depth,)
        if args.only_depth is not None
        else range(2, args.max_depth + 1, 2)
    )
    for depth in depths:
        solver = ReductionSolver(
            oracle,
            args.nodes,
            args.seconds,
            args.red_width,
            guide,
        )
        solver.initial_depth = depth
        solver.stats.started = time.perf_counter()
        try:
            solved = solver.solve(Position.from_fen(fen), depth)
        except TimeoutError as exc:
            print("depth", depth, "stopped", exc, solver.stats)
            break
        elapsed = time.perf_counter() - solver.stats.started
        print("depth", depth, "solved", solved, "seconds", round(elapsed, 3), solver.stats)
        if solved:
            print(
                "strategy cards",
                len(solver.strategy),
                "winning double exits",
                len(solver.successful_doubles),
            )
            if args.output_cards is not None:
                from chinese_chess.endgame.strategy_card_gen import encode_cards
                from chinese_chess.endgame.strategy_cards import (
                    Card,
                    WIN,
                    cards,
                )

                merged = dict(cards())
                for key, move in solver.strategy.items():
                    card = Card(move, WIN)
                    previous = merged.get(key)
                    if previous is not None and previous != card:
                        raise ValueError("strategy card conflict at {}".format(key))
                    merged[key] = card
                args.output_cards.write_bytes(encode_cards(merged))
                print("wrote", len(merged), "cards ->", args.output_cards)
        if depth == 2 and not solved:
            root = Position.from_fen(fen)
            for child, coordinate in solver._children(root):
                print(
                    "refuted",
                    coordinate,
                    solver.refutations.get(solver._key(child)),
                )
        if solved:
            break
    if guide is not None:
        guide.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
