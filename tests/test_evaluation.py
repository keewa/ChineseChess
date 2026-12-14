import unittest

from chinese_chess.evaluation import evaluate, evaluate_for_side
from chinese_chess.position import Position, START_FEN


class EvaluationTests(unittest.TestCase):
    def test_initial_position_is_balanced(self):
        position = Position.from_fen(START_FEN)
        self.assertEqual(evaluate(position), 0)
        self.assertEqual(evaluate_for_side(position), 0)

    def test_extra_rook_gives_red_a_material_advantage(self):
        position = Position.from_fen(
            "5k3/9/9/9/9/9/9/9/R8/4K4 w - - 0 1"
        )
        self.assertGreater(evaluate(position), 800)

    def test_crossing_river_improves_pawn_evaluation(self):
        before = Position.from_fen(
            "5k3/9/9/9/9/4P4/9/9/9/4K4 w - - 0 1"
        )
        after = Position.from_fen(
            "5k3/9/9/9/4P4/9/9/9/9/4K4 w - - 0 1"
        )
        self.assertGreater(evaluate(after), evaluate(before))

    def test_score_is_relative_to_side_to_move(self):
        red = Position.from_fen(
            "5k3/9/9/9/9/9/9/9/R8/4K4 w - - 0 1"
        )
        black = Position.from_fen(red.fen().replace(" w ", " b "))
        self.assertEqual(evaluate_for_side(black), -evaluate_for_side(red))


if __name__ == "__main__":
    unittest.main()
