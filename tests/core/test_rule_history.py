import unittest

from chinese_chess.core.layout import BLACK, PIECES_PER_SIDE, RED
from chinese_chess.core.position import Position, START_FEN
from chinese_chess.core.rules import PositionKey, RuleHistory


class RuleHistoryTests(unittest.TestCase):
    def test_replaying_moves_records_position_identity_and_repetitions(self):
        history = RuleHistory.from_fen(
            START_FEN,
            ("h0g2", "h9g7", "g2h0", "g7h9"),
        )

        self.assertEqual(len(history), 4)
        self.assertEqual(
            history.entries[-1].key,
            PositionKey.from_position(Position.from_fen(START_FEN)),
        )
        self.assertEqual(history.occurrences(), (0, 4))
        self.assertEqual(history.occurrences(history.root_key), (0, 4))

    def test_position_identity_is_independent_of_move_counters(self):
        first = Position.from_fen(START_FEN)
        second = Position.from_fen(START_FEN.replace("0 1", "17 23"))

        self.assertEqual(
            PositionKey.from_position(first),
            PositionKey.from_position(second),
        )

    def test_move_records_capture_check_and_turn_facts(self):
        capture_history = RuleHistory.from_fen(
            "5k3/r8/9/9/9/R8/9/9/9/4K4 w - - 0 1",
            ("a4a8",),
        )
        capture = capture_history.entries[0]
        self.assertIsNotNone(capture.captured_piece)
        self.assertEqual(capture.captured_piece // PIECES_PER_SIDE, BLACK)
        self.assertEqual(capture.mover, RED)
        self.assertEqual(capture.fullmove_number, 1)

        check_history = RuleHistory.from_fen(
            "4k4/9/9/9/9/9/9/9/4R4/4K4 w - - 0 1",
            ("e1e8",),
        )
        self.assertTrue(check_history.entries[0].gave_check)

    def test_record_move_rejects_a_position_before_the_move(self):
        position = Position.from_fen(START_FEN)
        move = next(
            move for move in position.legal_moves() if move.coordinate() == "h0g2"
        )
        history = RuleHistory(position)

        with self.assertRaises(ValueError):
            history.record_move(position, move, None)

    def test_copy_and_truncate_do_not_change_the_original_history(self):
        history = RuleHistory.from_fen(START_FEN, ("h0g2", "h9g7"))
        duplicate = history.copy()

        duplicate.truncate(1)
        duplicate.truncate(0)

        self.assertEqual(len(duplicate), 0)
        self.assertEqual(len(history), 2)
        with self.assertRaises(ValueError):
            history.truncate(3)
        with self.assertRaises(ValueError):
            history.truncate(-1)

    def test_illegal_history_move_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "illegal history move"):
            RuleHistory.from_fen(START_FEN, ("a0a9",))


if __name__ == "__main__":
    unittest.main()
