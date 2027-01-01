from __future__ import annotations

import time
import unittest

from chinese_chess.core.position import Position, START_FEN
from chinese_chess.core.rules import RuleHistory
from chinese_chess.match.engine_client import EngineEvent
from chinese_chess.search import RESOLUTION_STRATEGY, STRATEGY_WIN_SCORE
from chinese_chess.study.engine import NEXT_MOVE_DELAY, StudyEngine


class _FakeEngine:
    def __init__(self) -> None:
        self.events = []
        self.searches = []
        self.cancelled = 0
        self.closed = False
        self.natural_limit = True
        self._next_id = 0

    def set_natural_limit(self, enabled):
        self.natural_limit = enabled

    def start_search(self, moves, depth=3, time_limit=None, mate_policy="shortest", fen=None):
        self._next_id += 1
        self.searches.append((self._next_id, tuple(moves), depth, fen))
        return self._next_id

    def cancel_search(self):
        self.cancelled += 1

    def poll_events(self):
        events = list(self.events)
        self.events.clear()
        return events

    def close(self):
        self.closed = True


class StudyEngineTest(unittest.TestCase):
    def test_prepare_starts_the_engine_without_searching(self):
        fake = _FakeEngine()
        engine = StudyEngine(engine_factory=lambda: fake)

        self.assertTrue(engine.prepare())
        self.assertEqual(fake.searches, [])
        self.assertFalse(fake.closed)

    def test_single_move_uses_current_position_and_reports_red_score(self):
        fake = _FakeEngine()
        engine = StudyEngine(engine_factory=lambda: fake, depth=6)
        red_fen = "4rk3/9/9/9/9/9/9/9/9/4K4 w - - 0 1"
        self.assertTrue(engine.request_move(red_fen))
        search_id = fake.searches[0][0]
        fake.events = [
            EngineEvent(
                "info",
                "info depth 6 score 45 nodes 10 time 1 pv a0a1",
                search_id,
            ),
            EngineEvent("bestmove", "bestmove a0a1", search_id),
        ]
        self.assertEqual(engine.poll(red_fen, 0.1), "a0a1")
        status = engine.status()
        self.assertFalse(status.searching)
        self.assertEqual(status.score, 45)
        self.assertEqual(fake.searches[0][2:], (6, red_fen))

        black_fen = red_fen.replace(" w ", " b ")
        engine.request_move(black_fen)
        search_id = fake.searches[1][0]
        fake.events = [
            EngineEvent("info", "info depth 6 score 45", search_id),
            EngineEvent("bestmove", "bestmove a0a1", search_id),
        ]
        engine.poll(black_fen, 0.3)
        self.assertEqual(engine.status().score, -45)

    def test_strategy_resolution_is_cached_and_converted_to_red_view(self):
        fake = _FakeEngine()
        engine = StudyEngine(engine_factory=lambda: fake, depth=8)
        black_fen = "4k4/9/9/9/9/9/9/9/9/4K4 b - - 0 1"
        history = RuleHistory(Position.from_fen(black_fen))

        self.assertTrue(engine.request_move(history))
        search_id = fake.searches[0][0]
        fake.events = [
            EngineEvent(
                "info",
                "info depth 8 score {} nodes 0 time 0 "
                "resolution {} pv a0a1".format(
                    STRATEGY_WIN_SCORE,
                    RESOLUTION_STRATEGY,
                ),
                search_id,
            ),
            EngineEvent("bestmove", "bestmove a0a1", search_id),
        ]
        self.assertEqual(engine.poll(history, 0.1), "a0a1")
        status = engine.status()
        self.assertEqual(status.score, -STRATEGY_WIN_SCORE)
        self.assertEqual(status.resolution, RESOLUTION_STRATEGY)

        engine.interrupt(clear_score=False)
        engine.restore_score(history)
        self.assertEqual(engine.status().score, -STRATEGY_WIN_SCORE)
        self.assertEqual(engine.status().resolution, RESOLUTION_STRATEGY)

    def test_real_engine_reports_a_root_strategy_card_in_study(self):
        fen = "4k4/2P1a4/4b4/3P5/6b2/9/9/9/9/4K4 w - - 0 1"
        history = RuleHistory(Position.from_fen(fen))
        engine = StudyEngine(depth=8, threads=2)
        try:
            self.assertTrue(engine.prepare())
            self.assertTrue(engine.request_move(history))
            deadline = time.perf_counter() + 5.0
            move = None
            while move is None and time.perf_counter() < deadline:
                move = engine.poll(history, time.perf_counter())
                if move is None:
                    time.sleep(0.01)
            self.assertIsNotNone(move)
            status = engine.status()
            self.assertEqual(status.score, STRATEGY_WIN_SCORE)
            self.assertEqual(status.resolution, RESOLUTION_STRATEGY)
        finally:
            engine.close()

    def test_continuous_mode_moves_both_sides_until_stopped(self):
        fake = _FakeEngine()
        engine = StudyEngine(engine_factory=lambda: fake, depth=4)
        fen = "4k4/9/9/9/9/9/9/9/9/4K4 w - - 0 1"
        self.assertTrue(engine.toggle_continuous(fen))
        search_id = fake.searches[0][0]
        fake.events = [EngineEvent("bestmove", "bestmove a0a1", search_id)]
        self.assertEqual(engine.poll(fen, 0.01), "a0a1")
        self.assertTrue(engine.status().continuous)
        next_fen = fen.replace(" w ", " b ")
        self.assertIsNone(engine.poll(next_fen, 0.02))
        self.assertEqual(len(fake.searches), 1)
        engine.poll(next_fen, 0.02 + NEXT_MOVE_DELAY)
        self.assertEqual(len(fake.searches), 2)
        self.assertEqual(fake.searches[1][3], next_fen)
        engine.stop()
        self.assertFalse(engine.status().continuous)
        self.assertEqual(fake.cancelled, 1)

    def test_depth_change_applies_to_the_next_continuous_search(self):
        fake = _FakeEngine()
        engine = StudyEngine(engine_factory=lambda: fake, depth=8)
        fen = "4k4/9/9/9/9/9/9/9/9/4K4 w - - 0 1"
        engine.toggle_continuous(fen)
        self.assertTrue(engine.change_depth(1, 0.5))
        engine.poll(fen, 0.5)
        self.assertEqual(fake.searches[-1][2], 9)
        self.assertEqual(engine.status().depth, 9)

    def test_search_receives_the_study_root_and_its_move_history(self):
        fake = _FakeEngine()
        engine = StudyEngine(engine_factory=lambda: fake, depth=5)
        history = RuleHistory.from_fen(
            START_FEN,
            ("h0g2", "h9g7"),
        )

        self.assertTrue(engine.request_move(history))

        search_id, moves, depth, fen = fake.searches[0]
        self.assertEqual(moves, ("h0g2", "h9g7"))
        self.assertEqual(depth, 5)
        self.assertEqual(fen, START_FEN)
        fake.events = [
            EngineEvent("bestmove", "bestmove a0a1", search_id)
        ]
        self.assertEqual(engine.poll(history, 0.1), "a0a1")

    def test_study_engine_disables_natural_limit(self):
        fake = _FakeEngine()
        engine = StudyEngine(engine_factory=lambda: fake, depth=4)
        fen = "4k4/9/9/9/9/9/9/9/9/4K4 w - - 0 1"

        self.assertTrue(engine.request_move(fen))
        self.assertFalse(fake.natural_limit)

    def test_restoring_a_previously_scored_position_keeps_its_score(self):
        fake = _FakeEngine()
        engine = StudyEngine(engine_factory=lambda: fake, depth=4)
        first = RuleHistory.from_fen(START_FEN, ("h0g2", "h9g7"))
        second = RuleHistory.from_fen(START_FEN, ("h0g2",))

        engine.request_move(first)
        search_id = fake.searches[0][0]
        fake.events = [
            EngineEvent("info", "info depth 4 score 80", search_id),
            EngineEvent("bestmove", "bestmove a0a1", search_id),
        ]
        engine.poll(first, 0.1)
        self.assertEqual(engine.status().score, 80)

        engine.interrupt(clear_score=False)
        engine.restore_score(second)
        self.assertIsNone(engine.status().score)
        engine.restore_score(first)
        self.assertEqual(engine.status().score, 80)

        engine.reset_scores()
        engine.restore_score(first)
        self.assertIsNone(engine.status().score)

    def test_terminal_kind_is_reported_and_cached_with_score(self):
        fake = _FakeEngine()
        engine = StudyEngine(engine_factory=lambda: fake, depth=4)
        history = RuleHistory.from_fen(START_FEN, ("h0g2", "h9g7"))
        engine.request_move(history)
        search_id = fake.searches[0][0]
        fake.events = [
            EngineEvent(
                "info",
                "info depth 4 score 999997 nodes 10 time 1 "
                "terminal violation pv a0a1",
                search_id,
            ),
            EngineEvent("bestmove", "bestmove a0a1", search_id),
        ]
        engine.poll(history, 0.1)
        self.assertEqual(engine.status().terminal, "violation")

        engine.interrupt(clear_score=False)
        engine.restore_score(history)
        self.assertEqual(engine.status().terminal, "violation")

        engine.reset_scores()
        engine.restore_score(history)
        self.assertIsNone(engine.status().terminal)

    def test_failed_start_keeps_study_usable(self):
        def fail():
            raise OSError("engine missing")

        engine = StudyEngine(engine_factory=fail)
        fen = "4k4/9/9/9/9/9/9/9/9/4K4 w - - 0 1"
        self.assertFalse(engine.request_move(fen))
        status = engine.status()
        self.assertFalse(status.searching)
        self.assertIn("engine missing", status.error)


if __name__ == "__main__":
    unittest.main()
