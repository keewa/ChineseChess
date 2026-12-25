import unittest
from time import perf_counter

from chinese_chess.core.position import Position, START_FEN
from chinese_chess.core.rules import RuleHistory
from chinese_chess.search import (
    MATE_POLICY_FIRST,
    MATE_POLICY_SHORTEST,
    MATE_SCORE,
    mate_distance,
    search,
)


class SearchTests(unittest.TestCase):
    def test_mate_distance_and_finish_policies_stop_immediately(self):
        position = Position.from_fen(
            "3aka3/4a4/9/1N7/9/9/9/9/9/3K5 w - - 0 1"
        )

        for policy in (MATE_POLICY_FIRST, MATE_POLICY_SHORTEST):
            with self.subTest(policy=policy):
                result = search(
                    position,
                    6,
                    backend="python",
                    mate_policy=policy,
                )
                self.assertEqual(result.depth, 1)
                self.assertEqual(result.mate_plies, 1)
                self.assertEqual(result.iterations[0].mate_plies, 1)

        self.assertIsNone(
            mate_distance(
                search(Position.from_fen(START_FEN), 1, backend="python").score
            )
        )

    def test_unknown_mate_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            search(
                Position.from_fen(START_FEN),
                1,
                backend="python",
                mate_policy="unknown",
            )

    def test_null_move_does_not_hide_a_forced_mate_at_depth_five(self):
        position = Position.from_fen(
            "r1bakabnr/7R1/9/p1p1C1p1p/9/9/"
            "P1c1P3P/C1N5B/4A4/1Rc1KA3 b - - 2 12"
        )

        result = search(position, 5)

        self.assertIsNotNone(result.best_move)
        self.assertNotEqual(result.best_move.coordinate(), "c0c1")

    def test_full_window_search_keeps_a_late_quiet_mating_move(self):
        fen = (
            "r1bakabnr/7R1/9/p1p1C1p1p/2c6/9/"
            "P3P3c/2C5B/4N4/1RBAKA3 b - - 0 12"
        )
        root = Position.from_fen(fen)

        result = search(root, 6)

        self.assertIsNotNone(result.best_move)
        self.assertNotEqual(result.best_move.coordinate(), "i3i5")

        history = RuleHistory.from_fen(fen, ("i3i5",))
        after_retreat = history.rebuild_position()
        reply = search(after_retreat, 5, rule_history=history)
        self.assertGreaterEqual(reply.score, MATE_SCORE - 1_000)

    def test_position_with_no_legal_moves_is_a_loss(self):
        position = Position.from_fen(
            "3rkr3/9/9/9/9/9/9/9/9/4K4 w - - 0 1"
        )
        result = search(position, 1)
        self.assertIsNone(result.best_move)
        self.assertLess(result.score, -MATE_SCORE + 10)

    def test_expired_deadline_returns_a_legal_fallback(self):
        position = Position.from_fen(START_FEN)
        result = search(
            position,
            64,
            deadline=perf_counter() - 1,
        )
        self.assertEqual(result.depth, 0)
        self.assertIsNotNone(result.best_move)
        self.assertIn(result.best_move, position.legal_moves())

    def test_stop_callback_aborts_the_search(self):
        checks = [0]

        def stop_requested():
            checks[0] += 1
            return checks[0] >= 2

        result = search(
            Position.from_fen(START_FEN),
            64,
            stop_requested=stop_requested,
        )
        self.assertLess(result.depth, 64)
        self.assertIsNotNone(result.best_move)


if __name__ == "__main__":
    unittest.main()
