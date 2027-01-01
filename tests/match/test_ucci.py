import io
import queue
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch

from chinese_chess.core.position import Position, START_FEN
from chinese_chess.core.rules import NATURAL_LIMIT_PLIES, RuleHistory
from chinese_chess.endgame import strategy_cards
from chinese_chess.search import (
    IterationInfo,
    RESOLUTION_STRATEGY,
    SearchResult,
    STRATEGY_WIN_SCORE,
    TranspositionSizePolicy,
)
from chinese_chess.match.ucci import UcciEngine


def run_engine(commands):
    return subprocess.run(
        [sys.executable, "-m", "chinese_chess.match.ucci"],
        input="\n".join(commands) + "\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=15,
    )


class RunningEngine:
    def __init__(self):
        self.process = subprocess.Popen(
            [sys.executable, "-m", "chinese_chess.match.ucci"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self._read_lines, daemon=True)
        self.reader.start()

    def _read_lines(self):
        for line in self.process.stdout:
            self.lines.put(line.rstrip("\r\n"))

    def send(self, command):
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def read_until(self, predicate, timeout=5):
        received = []
        deadline = time.perf_counter() + timeout
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                self.fail("timed out; output: {}".format("\n".join(received)))
            line = self.lines.get(timeout=remaining)
            received.append(line)
            if predicate(line):
                return received

    def fail(self, message):
        self.process.kill()
        self.process.wait(timeout=5)
        raise AssertionError(message)

    def close(self):
        if self.process.poll() is None:
            try:
                self.send("quit")
            except (BrokenPipeError, ValueError):
                pass
            self.process.wait(timeout=5)
        stderr = self.process.stderr.read()
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if stream is not None and not stream.closed:
                stream.close()
        if stderr:
            raise AssertionError(stderr)


class UcciProcessTests(unittest.TestCase):
    def test_iteration_reports_use_cumulative_nodes(self):
        output = io.StringIO()
        engine = UcciEngine(io.StringIO(), output)
        engine.set_position(["startpos", "moves", "h0g2"])

        def fake_search(
            position,
            max_depth,
            deadline=None,
            stop_requested=None,
            on_iteration=None,
            rule_history=None,
            node_limit=None,
            evaluator=None,
            mate_policy=None,
            active_transposition_size_log=None,
        ):
            self.assertEqual(len(rule_history), 1)
            self.assertIsNone(node_limit)
            self.assertEqual(mate_policy, "shortest")
            on_iteration(IterationInfo(1, 5, 100, ()))
            on_iteration(IterationInfo(2, 8, 50, ()))
            return SearchResult(None, 8, 2, 150, (), ())

        with patch(
            "chinese_chess.match.ucci.Searcher.search",
            side_effect=fake_search,
        ):
            engine.start_search(["depth", "2"])
            engine.wait_for_search()

        lines = output.getvalue().splitlines()
        self.assertIn("info depth 1 score 5 nodes 100", lines[0])
        self.assertIn("info depth 2 score 8 nodes 150", lines[1])

    def test_node_limit_is_passed_to_search(self):
        output = io.StringIO()
        engine = UcciEngine(io.StringIO(), output)
        engine.set_position(["startpos"])

        def fake_search(
            position,
            max_depth,
            deadline=None,
            stop_requested=None,
            on_iteration=None,
            rule_history=None,
            node_limit=None,
            evaluator=None,
            mate_policy=None,
            active_transposition_size_log=None,
        ):
            self.assertEqual(node_limit, 200)
            self.assertEqual(mate_policy, "shortest")
            return SearchResult(None, 0, 1, 200, (), ())

        with patch(
            "chinese_chess.match.ucci.Searcher.search",
            side_effect=fake_search,
        ):
            engine.start_search(["depth", "8", "nodes", "200"])
            engine.wait_for_search()

        self.assertIn("nobestmove", output.getvalue())

    def test_caller_policy_selects_the_active_table_size(self):
        output = io.StringIO()
        engine = UcciEngine(
            io.StringIO(),
            output,
            transposition_size_log=19,
            table_size_policy=TranspositionSizePolicy(
                shallow_size_log=17,
                deep_size_log=18,
                deep_depth_threshold=12,
            ),
        )
        engine.set_position(["startpos"])
        observed = []

        def fake_search(
            position,
            max_depth,
            deadline=None,
            stop_requested=None,
            on_iteration=None,
            rule_history=None,
            node_limit=None,
            evaluator=None,
            mate_policy=None,
            active_transposition_size_log=None,
        ):
            observed.append(active_transposition_size_log)
            return SearchResult(None, 0, 1, 1, (), ())

        with patch(
            "chinese_chess.match.ucci.Searcher.search",
            side_effect=fake_search,
        ):
            engine.start_search(["depth", "12"])
            engine.wait_for_search()

        self.assertEqual(observed, [18])

    def test_mate_policy_is_passed_to_search(self):
        output = io.StringIO()
        engine = UcciEngine(io.StringIO(), output)
        engine.set_position(["startpos"])

        def fake_search(
            position,
            max_depth,
            deadline=None,
            stop_requested=None,
            on_iteration=None,
            rule_history=None,
            node_limit=None,
            evaluator=None,
            mate_policy=None,
            active_transposition_size_log=None,
        ):
            self.assertEqual(mate_policy, "first")
            return SearchResult(None, 0, 1, 1, (), ())

        with patch(
            "chinese_chess.match.ucci.Searcher.search",
            side_effect=fake_search,
        ):
            engine.start_search(["depth", "2", "matepolicy", "first"])
            engine.wait_for_search()

    def test_new_game_resets_the_position(self):
        engine = UcciEngine(io.StringIO(), io.StringIO())
        engine.handle("position startpos moves b0c2")
        self.assertEqual(engine.position.side_text, "b")
        with patch.object(engine.searcher, "clear") as clear:
            engine.handle("ucinewgame")
        clear.assert_called_once_with()
        self.assertEqual(engine.position.fen(), START_FEN)

    def test_engine_start_warms_cards_once_across_new_games(self):
        with patch(
            "chinese_chess.match.ucci._native_strategy_cards"
        ) as warm_cards:
            engine = UcciEngine(io.StringIO(), io.StringIO())
            warm_cards.assert_called_once_with()
            with patch.object(engine.searcher, "clear"):
                engine.handle("ucinewgame")
            warm_cards.assert_called_once_with()

    def test_root_strategy_card_emits_a_final_result(self):
        output = io.StringIO()
        engine = UcciEngine(io.StringIO(), output)
        fen = "4k4/2P1a4/4b4/3P5/6b2/9/9/9/9/4K4 w - - 0 1"
        card_move, _ = strategy_cards.card(Position.from_fen(fen))
        engine.handle("position fen {}".format(fen))
        engine.handle("go depth 8")
        engine.wait_for_search()

        lines = output.getvalue().splitlines()
        info = [
            line
            for line in lines
            if line.startswith("info depth 8 ")
        ]
        self.assertEqual(len(info), 1)
        self.assertIn("score {}".format(STRATEGY_WIN_SCORE), info[0])
        self.assertIn("nodes 0", info[0])
        self.assertIn("resolution {}".format(RESOLUTION_STRATEGY), info[0])
        self.assertEqual(
            lines[-1],
            "bestmove {}".format(card_move.coordinate()),
        )

    def test_root_draw_card_is_identified_without_a_special_nonzero_score(self):
        (board, side), _ = next(
            item
            for item in strategy_cards.cards().items()
            if item[1].result == 0
        )
        fen = "{} {} - - 0 1".format(board, "w" if side == 0 else "b")
        output = io.StringIO()
        engine = UcciEngine(io.StringIO(), output)
        engine.handle("position fen {}".format(fen))
        engine.handle("go depth 8")
        engine.wait_for_search()

        info = [
            line
            for line in output.getvalue().splitlines()
            if line.startswith("info depth 8 ")
        ]
        self.assertEqual(len(info), 1)
        self.assertIn("score 0", info[0])
        self.assertIn("resolution {}".format(RESOLUTION_STRATEGY), info[0])

    def test_handshake_ready_and_depth_search(self):
        engine = RunningEngine()
        try:
            engine.send("ucci")
            handshake = engine.read_until(lambda line: line == "ucciok")
            self.assertIn("id name ChineseChess", handshake)
            engine.send("isready")
            self.assertEqual(engine.read_until(lambda line: line == "readyok"), ["readyok"])
            engine.send("position startpos")
            engine.send("go depth 2")
            search = engine.read_until(lambda line: line.startswith("bestmove "))
            self.assertTrue(any(line.startswith("info depth 2 ") for line in search))
            engine.send("quit")
            self.assertEqual(engine.read_until(lambda line: line == "bye"), ["bye"])
        finally:
            engine.close()

    def test_time_limited_search_finishes(self):
        engine = RunningEngine()
        try:
            engine.send("ucci")
            engine.read_until(lambda line: line == "ucciok")
            engine.send("position startpos")
            started = time.perf_counter()
            engine.send("go time 200 increment 0")
            engine.read_until(lambda line: line.startswith("bestmove "))
            elapsed = time.perf_counter() - started
            self.assertLess(elapsed, 2.0)
        finally:
            engine.close()

    def test_movetime_limits_depth_and_time_together(self):
        engine = RunningEngine()
        try:
            engine.send("ucci")
            engine.read_until(lambda line: line == "ucciok")
            engine.send("position startpos")
            started = time.perf_counter()
            engine.send("go depth 64 movetime 200")
            engine.read_until(lambda line: line.startswith("bestmove "))
            elapsed = time.perf_counter() - started
            self.assertGreaterEqual(elapsed, 0.19)
            self.assertLess(elapsed, 2.0)
        finally:
            engine.close()

    def test_position_rejects_illegal_move_without_crashing(self):
        result = run_engine(
            (
                "ucci",
                "position fen rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/"
                "P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1 moves a0a9",
                "isready",
                "quit",
            )
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("info string error: illegal move: a0a9", result.stdout)
        self.assertIn("readyok", result.stdout)
        self.assertIn("bye", result.stdout)

    def test_stop_returns_a_bestmove(self):
        result = run_engine(
            (
                "ucci",
                "position startpos",
                "go depth 64",
                "stop",
                "quit",
            )
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(result.stdout, r"(?m)^(bestmove [a-i][0-9][a-i][0-9]|nobestmove)$")

    def test_idle_stop_does_not_pretend_a_search_finished(self):
        result = run_engine(
            (
                "ucci",
                "position startpos",
                "stop",
                "isready",
                "quit",
            )
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("nobestmove", result.stdout)
        self.assertNotIn("bestmove ", result.stdout)
        self.assertIn("readyok", result.stdout)

    def test_natural_limit_option_controls_long_endgame_search(self):
        fen = "5k3/9/9/9/9/9/9/9/9/R4K3 w - - 0 1"
        history = RuleHistory(Position.from_fen(fen))
        history._capture_age = NATURAL_LIMIT_PLIES

        def final_score(enabled):
            output = io.StringIO()
            engine = UcciEngine(io.StringIO(), output)
            engine.handle(
                "setoption naturallimit {}".format(
                    "true" if enabled else "false"
                )
            )
            engine.position = history.rebuild_position()
            engine.rule_history = history.copy()
            engine.start_search(["depth", "3"])
            engine.wait_for_search()
            for line in output.getvalue().splitlines():
                if line.startswith("info depth 3 score "):
                    return int(line.split()[4])
            self.fail("missing depth 3 score: {}".format(output.getvalue()))

        self.assertEqual(final_score(True), 0)
        self.assertGreater(final_score(False), 0)


if __name__ == "__main__":
    unittest.main()
