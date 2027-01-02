from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from typing import IO, List, Optional, Sequence, Tuple

from chinese_chess.core.evaluation import BASELINE_EVALUATOR, Evaluator
from chinese_chess.endgame import strategy_cards
from ..nnue import NNUEEvaluator, load_model
from chinese_chess.core.position import Move, Position, START_FEN
from chinese_chess.search.root_perturbation import (
    DEFAULT_ROOT_PERTURBATION_SEED,
    ROOT_PERTURBATION_CANDIDATES,
    ROOT_PERTURBATION_DEPTH,
    ROOT_PERTURBATION_MARGIN_CP,
    ROOT_PERTURBATION_WINDOW_PLIES,
    RootPerturbationConfig,
    choose_root_candidate,
    score_root_moves,
)
from chinese_chess.search.native_backend import _native_strategy_cards
from chinese_chess.core.rules import RuleHistory
from ..search.terminal import classify_terminal
from ..search import (
    DEFAULT_TRANSPOSITION_SIZE_POLICY,
    DEEP_TRANSPOSITION_SIZE_LOG,
    MATE_POLICIES,
    MATE_POLICY_SHORTEST,
    RESOLUTION_STRATEGY,
    STRATEGY_WIN_SCORE,
    IterationInfo,
    SearchResult,
    Searcher,
    TranspositionSizePolicy,
)


def _strategy_resolution(
    position: Position,
    variation: Sequence[Move],
    score: int,
) -> Optional[str]:
    if abs(score) == STRATEGY_WIN_SCORE:
        return RESOLUTION_STRATEGY
    if score != 0 or not variation:
        return None
    board = Position.from_fen(position.fen())
    for move in variation:
        entry = strategy_cards.card(board)
        if (
            entry is not None
            and entry[0].from_square == move.from_square
            and entry[0].to_square == move.to_square
        ):
            return RESOLUTION_STRATEGY
        board.push(move)
    return None


class UcciEngine:
    def __init__(
        self,
        input_stream: IO[str],
        output_stream: IO[str],
        evaluator: Evaluator = BASELINE_EVALUATOR,
        transposition_size_log: int = DEEP_TRANSPOSITION_SIZE_LOG,
        active_transposition_size_log: Optional[int] = None,
        table_size_policy: TranspositionSizePolicy = (
            DEFAULT_TRANSPOSITION_SIZE_POLICY
        ),
        threads: int = 1,
    ) -> None:
        self.input = input_stream
        self.output = output_stream
        self.evaluator = evaluator
        self.transposition_size_log = transposition_size_log
        self.active_transposition_size_log = active_transposition_size_log
        self.table_size_policy = table_size_policy
        if threads < 1:
            raise ValueError("threads must be at least 1")
        self.searcher = Searcher(
            evaluator=evaluator,
            transposition_size_log=transposition_size_log,
            threads=threads,
            avoid_repetition=True,
        )
        _native_strategy_cards()
        self.position = Position.from_fen(START_FEN)
        self.rule_history = RuleHistory(self.position)
        self.use_milliseconds = True
        self.stop_event = threading.Event()
        self.search_thread: Optional[threading.Thread] = None
        self.search_active = False
        self.search_started = 0.0
        self.last_best_move: Optional[Move] = None
        self.last_score = 0
        self.last_depth = 0
        self.output_lock = threading.Lock()
        self.quitting = False

    def _active_size_log(
        self,
        max_depth: int,
        node_limit: Optional[int],
    ) -> int:
        if self.active_transposition_size_log is not None:
            return self.active_transposition_size_log
        return self.table_size_policy.select(
            max_depth,
            node_limit,
            self.transposition_size_log,
        )

    def write(self, line: str) -> None:
        with self.output_lock:
            print(line, file=self.output, flush=True)

    def run(self) -> None:
        while not self.quitting:
            line = self.input.readline()
            if not line:
                break
            self.handle(line.strip())
        self.stop_search()
        self.wait_for_search()

    def handle(self, line: str) -> None:
        if not line:
            return
        parts = line.split()
        command = parts[0].lower()

        if command == "ucci":
            self.write("id name ChineseChess")
            self.write("id author keewa")
            self.write("option usemillisec type check default true")
            self.write("ucciok")
        elif command == "isready":
            self.write("readyok")
        elif command == "ucinewgame":
            if self.search_active:
                self.stop_search()
                self.wait_for_search()
            self.position = Position.from_fen(START_FEN)
            self.rule_history = RuleHistory(self.position)
            self.searcher.clear()
        elif command == "position":
            if self.search_active:
                return
            self.set_position(parts[1:])
        elif command == "go":
            if self.search_active:
                return
            self.start_search(parts[1:])
        elif command == "rootcandidates":
            if self.search_active:
                self.write("rootcandidatesok")
                return
            self.handle_root_candidates(parts[1:])
        elif command == "stop":
            if self.search_active:
                self.stop_search()
        elif command == "setoption":
            self.set_option(parts[1:])
        elif command == "quit":
            self.stop_search()
            self.wait_for_search()
            self.write("bye")
            self.quitting = True

    def set_option(self, args: Sequence[str]) -> None:
        if self.search_active:
            return
        if len(args) == 2 and args[0].lower() == "usemillisec":
            value = args[1].lower()
            if value in ("true", "false"):
                self.use_milliseconds = value == "true"
            else:
                self.write("info string error: usemillisec must be true or false")
        elif len(args) == 2 and args[0].lower() == "naturallimit":
            value = args[1].lower()
            if value in ("true", "false"):
                self.searcher.natural_limit_enabled = value == "true"
            else:
                self.write("info string error: naturallimit must be true or false")
        elif len(args) == 2 and args[0].lower() == "threads":
            try:
                threads = int(args[1])
                self.searcher.set_threads(threads)
            except ValueError:
                self.write(
                    "info string error: threads must be at least 1"
                )

    def set_position(self, args: Sequence[str]) -> None:
        if not args:
            self.write("info string error: missing position")
            return

        moves: Sequence[str] = ()
        if "moves" in args:
            moves_index = args.index("moves")
            position_args = args[:moves_index]
            moves = args[moves_index + 1 :]
        else:
            position_args = args

        if position_args[0].lower() == "startpos":
            fen = START_FEN
        elif position_args[0].lower() == "fen" and len(position_args) == 7:
            fen = " ".join(position_args[1:])
        else:
            self.write("info string error: invalid position")
            return

        try:
            position = Position.from_fen(fen)
            history = RuleHistory(position)
            for coordinate in moves:
                move = self.find_legal_move(position, coordinate)
                captured = position.piece_at(move.to_square)
                position.push(move)
                history.record_move(position, move, captured)
        except ValueError as exc:
            self.write("info string error: {}".format(exc))
            return
        self.position = position
        self.rule_history = history

    def find_legal_move(self, position: Position, coordinate: str) -> Move:
        for move in position.legal_moves():
            if move.coordinate() == coordinate:
                return move
        raise ValueError("illegal move: {}".format(coordinate))

    def search_limits(
        self,
        args: Sequence[str],
    ) -> Tuple[int, Optional[float], Optional[int], str]:
        max_depth = 3
        budget_ms: Optional[float] = None
        exact_budget_ms: Optional[float] = None
        time_ms: Optional[float] = None
        increment_ms = 0.0
        node_limit: Optional[int] = None
        mate_policy = MATE_POLICY_SHORTEST
        index = 0
        while index < len(args):
            token = args[index].lower()
            if token == "depth" and index + 1 < len(args):
                max_depth = int(args[index + 1])
                index += 2
            elif token == "time" and index + 1 < len(args):
                time_ms = float(args[index + 1])
                index += 2
            elif token == "movetime" and index + 1 < len(args):
                exact_budget_ms = float(args[index + 1])
                index += 2
            elif token == "increment" and index + 1 < len(args):
                increment_ms = float(args[index + 1])
                index += 2
            elif token == "nodes" and index + 1 < len(args):
                node_limit = int(args[index + 1])
                index += 2
            elif token == "matepolicy" and index + 1 < len(args):
                mate_policy = args[index + 1].lower()
                index += 2
            elif token == "infinite":
                max_depth = 64
                index += 1
            else:
                index += 1

        if max_depth < 1:
            raise ValueError("search depth must be at least 1")
        if node_limit is not None and node_limit < 1:
            raise ValueError("node limit must be at least 1")
        if mate_policy not in MATE_POLICIES:
            raise ValueError("unknown mate policy: {}".format(mate_policy))

        if exact_budget_ms is not None:
            budget_ms = max(1.0, exact_budget_ms)
        elif time_ms is not None:
            if not self.use_milliseconds:
                time_ms *= 1000
                increment_ms *= 1000
            remaining = max(1.0, time_ms)
            budget_ms = max(1.0, min(remaining / 20 + increment_ms / 2, remaining / 2))

        deadline = None
        if budget_ms is not None:
            deadline = time.perf_counter() + budget_ms / 1000
        return max_depth, deadline, node_limit, mate_policy

    def start_search(self, args: Sequence[str]) -> None:
        try:
            max_depth, deadline, node_limit, mate_policy = self.search_limits(
                args
            )
        except (TypeError, ValueError) as exc:
            self.write("info string error: {}".format(exc))
            return
        active_size_log = self._active_size_log(max_depth, node_limit)

        snapshot = Position.from_fen(self.position.fen())
        history_snapshot = self.rule_history.copy()
        self.stop_event.clear()
        self.search_active = True
        self.search_started = time.perf_counter()
        reported_nodes = 0

        def emit_info(
            depth: int,
            score: int,
            nodes: int,
            variation_moves: Sequence[Move],
        ) -> None:
            elapsed_ms = int((time.perf_counter() - self.search_started) * 1000)
            resolution = _strategy_resolution(
                snapshot,
                variation_moves,
                score,
            )
            terminal = classify_terminal(
                snapshot,
                history_snapshot,
                variation_moves,
                score,
                natural_limit_enabled=self.searcher.natural_limit_enabled,
                allow_rule_draw=resolution is not None,
            )
            if terminal is not None:
                resolution = None
            terminal_part = (
                ""
                if terminal is None
                else " terminal {}".format(terminal)
            )
            resolution_part = (
                ""
                if resolution is None
                else " resolution {}".format(resolution)
            )
            variation = " ".join(
                move.coordinate() for move in variation_moves
            )
            self.write(
                "info depth {} score {} nodes {} time {}{}{} pv {}".format(
                    depth,
                    score,
                    nodes,
                    elapsed_ms,
                    terminal_part,
                    resolution_part,
                    variation,
                )
            )

        def on_iteration(info: IterationInfo) -> None:
            nonlocal reported_nodes
            reported_nodes += info.nodes
            emit_info(
                info.depth,
                info.score,
                reported_nodes,
                info.principal_variation,
            )

        def worker() -> None:
            result = self.searcher.search(
                snapshot,
                max_depth,
                deadline=deadline,
                stop_requested=self.stop_event.is_set,
                on_iteration=on_iteration,
                rule_history=history_snapshot,
                node_limit=node_limit,
                mate_policy=mate_policy,
                active_transposition_size_log=active_size_log,
            )
            self.last_best_move = result.best_move
            self.last_score = result.score
            self.last_depth = result.depth
            if (
                not result.iterations
                and result.best_move is not None
                and strategy_cards.card(snapshot) is not None
            ):
                emit_info(
                    result.depth,
                    result.score,
                    reported_nodes + result.nodes,
                    result.principal_variation,
                )
            self.search_active = False
            self.write_bestmove(result)

        self.search_thread = threading.Thread(target=worker, daemon=True)
        self.search_thread.start()

    def write_bestmove(self, result: SearchResult) -> None:
        if result.best_move is None:
            self.write("nobestmove")
        else:
            self.write("bestmove {}".format(result.best_move.coordinate()))

    def handle_root_candidates(self, args: Sequence[str]) -> None:
        seed = DEFAULT_ROOT_PERTURBATION_SEED
        margin = ROOT_PERTURBATION_MARGIN_CP
        candidate_limit = ROOT_PERTURBATION_CANDIDATES
        start_ply = 1
        end_ply = ROOT_PERTURBATION_WINDOW_PLIES
        direct = False
        index = 0
        while index + 1 < len(args):
            token = args[index].lower()
            value = args[index + 1]
            try:
                if token == "seed":
                    seed = int(value)
                elif token == "margin":
                    margin = int(value)
                elif token == "limit":
                    candidate_limit = int(value)
                elif token == "start":
                    start_ply = int(value)
                elif token == "end":
                    end_ply = int(value)
                elif token == "direct":
                    direct = bool(int(value))
                else:
                    index += 1
                    continue
            except ValueError:
                self.write("info string error: invalid rootcandidates value")
                self.write("rootcandidatesok")
                return
            index += 2
        config = RootPerturbationConfig(
            enabled=True,
            seed=seed,
            score_margin_cp=margin,
            candidate_limit=candidate_limit,
            start_ply=start_ply,
            end_ply=end_ply,
        )
        try:
            config.validate()
        except ValueError as exc:
            self.write("info string error: {}".format(exc))
            self.write("rootcandidatesok")
            return
        selected, event = choose_root_candidate(
            config,
            seed,
            self.position,
            self.rule_history,
            None if direct else self.last_best_move,
            None if direct else self.last_score,
            ROOT_PERTURBATION_DEPTH if direct else self.last_depth,
            lambda position, history, moves, depth: score_root_moves(
                self.searcher,
                position,
                history,
                moves,
                depth,
                active_transposition_size_log=self._active_size_log(depth, None),
            ),
        )
        if selected is not None and event is not None:
            self.write(
                "rootcandidate "
                + json.dumps(
                    event.as_dict(),
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                )
            )
        self.write("rootcandidatesok")

    def stop_search(self) -> None:
        self.stop_event.set()

    def wait_for_search(self) -> None:
        if self.search_thread and self.search_thread.is_alive():
            self.search_thread.join()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Chinese chess UCCI engine")
    parser.add_argument("--nnue-model", type=Path)
    parser.add_argument(
        "--table-capacity-log",
        type=int,
        default=DEEP_TRANSPOSITION_SIZE_LOG,
    )
    parser.add_argument("--table-size-log", type=int)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    evaluator: Evaluator = BASELINE_EVALUATOR
    if args.nnue_model is not None:
        evaluator = NNUEEvaluator(load_model(args.nnue_model))
    UcciEngine(
        sys.stdin,
        sys.stdout,
        evaluator=evaluator,
        transposition_size_log=args.table_capacity_log,
        active_transposition_size_log=args.table_size_log,
        threads=args.threads,
    ).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
