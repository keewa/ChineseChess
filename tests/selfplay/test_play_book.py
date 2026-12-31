import random
import unittest

from chinese_chess.openings.play_book import DEFAULT_PLAY_BOOK_PATH, PlayBook
from chinese_chess.core.position import Position, START_FEN


class PlayBookChoiceTests(unittest.TestCase):
    def test_choices_stay_legal_and_follow_relative_weights(self):
        book = PlayBook.from_entries(
            {
                "": {
                    "a3a4": 3,
                    "b0c2": 1,
                    "e4e5": 50,
                }
            }
        )
        position = Position.from_fen(START_FEN)
        rng = random.Random(20261217)
        counts = {"a3a4": 0, "b0c2": 0}

        for _ in range(4000):
            choice = book.choose([], position.legal_moves(), rng)
            coordinate = choice.move.coordinate()
            self.assertIn(coordinate, counts)
            self.assertEqual(choice.weight, 3 if coordinate == "a3a4" else 1)
            self.assertEqual(choice.total_weight, 4)
            counts[coordinate] += 1

        self.assertTrue(0.68 < counts["a3a4"] / 4000 < 0.82)

    def test_query_uses_complete_move_history(self):
        book = PlayBook.from_entries({"h2e2": {"b9c7": 2}})
        position = Position.from_fen(START_FEN)
        position.push(
            next(
                move
                for move in position.legal_moves()
                if move.coordinate() == "h2e2"
            )
        )

        self.assertIsNone(
            book.choose([], position.legal_moves(), random.Random(0))
        )
        self.assertEqual(
            book.choose(
                ["h2e2"],
                position.legal_moves(),
                random.Random(0),
            ).move.coordinate(),
            "b9c7",
        )


class PlayBookStorageTests(unittest.TestCase):
    def test_bundled_book_can_play_legal_opening_sequences(self):
        self.assertTrue(DEFAULT_PLAY_BOOK_PATH.is_file())
        book = PlayBook.load()
        rng = random.Random(20261217)

        for _ in range(20):
            position = Position.from_fen(START_FEN)
            history = []
            for _ in range(64):
                legal_moves = position.legal_moves()
                choice = book.choose(history, legal_moves, rng)
                if choice is None:
                    break
                self.assertIn(choice.move, legal_moves)
                self.assertGreater(choice.weight, 0)
                self.assertGreaterEqual(choice.total_weight, choice.weight)
                history.append(choice.move.coordinate())
                position.push(choice.move)
            self.assertTrue(history)


if __name__ == "__main__":
    unittest.main()
