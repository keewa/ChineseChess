import unittest

from chinese_chess.core.evaluation import (
    _cannon_phase_adjustment,
    _rook_open_directions,
    _unblocked_horse_legs,
    evaluate,
    evaluate_for_side,
)
from chinese_chess.core.layout import BLACK, RED
from chinese_chess.core.position import Position, START_FEN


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

    def test_horse_leg_mobility_counts_only_unblocked_directions(self):
        open_horse = Position.from_fen(
            "4k4/9/9/9/9/4H4/9/9/9/4K4 w - - 0 1"
        )
        blocked_leg = Position.from_fen(
            "4k4/9/9/9/4p4/4H4/9/9/9/4K4 w - - 0 1"
        )
        friendly_landing = Position.from_fen(
            "4k4/9/9/3P5/9/4H4/9/9/9/4K4 w - - 0 1"
        )

        self.assertEqual(_unblocked_horse_legs(open_horse, RED), 4)
        self.assertEqual(_unblocked_horse_legs(blocked_leg, RED), 3)
        self.assertEqual(_unblocked_horse_legs(friendly_landing, RED), 4)
        self.assertEqual(_unblocked_horse_legs(open_horse, BLACK), 0)

    def test_rook_open_directions_check_only_adjacent_squares(self):
        open_rook = Position.from_fen(
            "5k3/9/9/9/4R4/9/9/9/9/3K5 w - - 0 1"
        )
        blocked_rook = Position.from_fen(
            "5k3/9/9/9/4RP3/9/9/9/9/3K5 w - - 0 1"
        )

        self.assertEqual(_rook_open_directions(open_rook, RED), 4)
        self.assertEqual(_rook_open_directions(blocked_rook, RED), 3)
        self.assertEqual(_rook_open_directions(open_rook, BLACK), 0)
        self.assertEqual(
            _rook_open_directions(Position.from_fen(START_FEN), RED),
            2,
        )

    def test_cannon_phase_adjustment_tracks_remaining_major_pieces(self):
        self.assertEqual(
            _cannon_phase_adjustment(Position.from_fen(START_FEN)),
            0,
        )
        one_cannon = Position.from_fen(
            "5k3/9/9/9/9/4C4/9/9/9/3K5 w - - 0 1"
        )
        cannon_and_rook = Position.from_fen(
            "5k3/9/9/9/r3C4/9/9/9/9/3K5 w - - 0 1"
        )
        self.assertEqual(_cannon_phase_adjustment(one_cannon), -46)
        self.assertEqual(_cannon_phase_adjustment(cannon_and_rook), -42)


if __name__ == "__main__":
    unittest.main()
