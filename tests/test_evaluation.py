import unittest

from chinese_chess.core.evaluation import (
    MAJOR_PHASE_VALUES,
    PAWN_ENDGAME_TABLE,
    PAWN_MIDGAME_TABLE,
    PHASE_MAX_WEIGHT,
    PIECE_VALUES,
    _cannon_phase_adjustment,
    _rook_open_directions,
    _unblocked_horse_legs,
    evaluate,
    evaluate_for_side,
    phase_weight,
)
from chinese_chess.core.layout import (
    ADVISOR,
    BLACK,
    BOARD_HEIGHT,
    BOARD_WIDTH,
    CANNON,
    ELEPHANT,
    HORSE,
    KING,
    PAWN,
    RED,
    ROOK,
)
from chinese_chess.core.position import Position, START_FEN


def _mirror_fen(fen):
    board, side, rest = fen.split(" ", 2)
    mirrored = "/".join(
        "".join(
            symbol.swapcase() if symbol.isalpha() else symbol
            for symbol in rank
        )
        for rank in reversed(board.split("/"))
    )
    return "{} {} {}".format(mirrored, "b" if side == "w" else "w", rest)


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

    def test_phase_weight_is_bounded_and_falls_with_major_material(self):
        full_score = 4 * sum(
            MAJOR_PHASE_VALUES[piece]
            for piece in (HORSE, ROOK, CANNON)
        )
        self.assertGreater(full_score, 0)
        weights = [
            phase_weight(score) for score in range(0, full_score + 1)
        ]
        self.assertTrue(
            all(0 <= weight <= PHASE_MAX_WEIGHT for weight in weights)
        )
        self.assertTrue(
            all(
                earlier >= later
                for earlier, later in zip(weights, weights[1:])
            )
        )
        self.assertEqual(phase_weight(0), PHASE_MAX_WEIGHT)
        self.assertEqual(phase_weight(full_score), 0)
        for piece in (KING, ADVISOR, ELEPHANT, PAWN):
            self.assertEqual(MAJOR_PHASE_VALUES[piece], 0)

    def test_pawn_tables_mirror_columns_and_keep_unreachable_rows_flat(self):
        base = PIECE_VALUES[PAWN]
        for table in (PAWN_MIDGAME_TABLE, PAWN_ENDGAME_TABLE):
            with self.subTest(table=table):
                for row in table:
                    self.assertEqual(row, tuple(reversed(row)))
                for row_index in (0, 1, 2, BOARD_HEIGHT - 1):
                    self.assertEqual(set(table[row_index]), {base})

    def test_palace_center_is_the_best_pawn_square_in_both_tables(self):
        center_row = BOARD_HEIGHT - 2
        center_col = BOARD_WIDTH // 2
        for table in (PAWN_MIDGAME_TABLE, PAWN_ENDGAME_TABLE):
            with self.subTest(table=table):
                peak = max(value for row in table for value in row)
                self.assertEqual(table[center_row][center_col], peak)

    def test_endgame_pawn_rises_towards_the_enemy_palace(self):
        center_row = BOARD_HEIGHT - 2
        center_col = BOARD_WIDTH // 2
        for midgame_row, endgame_row in zip(
            PAWN_MIDGAME_TABLE,
            PAWN_ENDGAME_TABLE,
        ):
            for col in range(BOARD_WIDTH):
                self.assertGreaterEqual(endgame_row[col], midgame_row[col])
        for row_index in (0, 1, 2, BOARD_HEIGHT - 1):
            self.assertEqual(
                PAWN_ENDGAME_TABLE[row_index],
                PAWN_MIDGAME_TABLE[row_index],
            )
        for row_index in range(3, center_row):
            self.assertTrue(
                all(
                    PAWN_ENDGAME_TABLE[row_index + 1][col]
                    >= PAWN_ENDGAME_TABLE[row_index][col]
                    for col in range(BOARD_WIDTH)
                )
            )
        uncrossed_peak = max(
            PAWN_ENDGAME_TABLE[row][col] - PAWN_MIDGAME_TABLE[row][col]
            for row in (3, 4)
            for col in range(BOARD_WIDTH)
        )
        for row_index in range(5, center_row + 1):
            self.assertTrue(
                all(
                    PAWN_ENDGAME_TABLE[row_index][col]
                    - PAWN_MIDGAME_TABLE[row_index][col]
                    > uncrossed_peak
                    for col in range(BOARD_WIDTH)
                )
            )
        peak = PAWN_ENDGAME_TABLE[center_row][center_col]
        self.assertGreater(peak, PIECE_VALUES[ADVISOR])
        self.assertGreater(peak, PIECE_VALUES[ELEPHANT])

    def test_pawn_phase_blends_between_midgame_and_endgame(self):
        def difference(before_fen, after_fen):
            return (
                evaluate(Position.from_fen(after_fen))
                - evaluate(Position.from_fen(before_fen))
            )

        midgame_difference = difference(
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/"
            "P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1",
            "rnbakabnr/4P4/1c5c1/p1p1p1p1p/9/9/"
            "P1P3P1P/1C5C1/9/RNBAKABNR w - - 0 1",
        )
        intermediate_difference = difference(
            "r3k3r/9/1N7/9/9/9/4P4/9/9/R3K3R w - - 0 1",
            "r3k3r/4P4/1N7/9/9/9/9/9/9/R3K3R w - - 0 1",
        )
        endgame_difference = difference(
            "4k4/9/9/9/9/9/4P4/9/9/4K4 w - - 0 1",
            "4k4/4P4/9/9/9/9/9/9/9/4K4 w - - 0 1",
        )
        self.assertGreater(midgame_difference, 0)
        self.assertGreater(intermediate_difference, midgame_difference)
        self.assertGreater(endgame_difference, intermediate_difference)

    def test_evaluation_is_mirror_symmetric(self):
        positions = (
            START_FEN,
            "rnbakabnr/4P4/1c5c1/p1p1p1p1p/9/9/"
            "P1P3P1P/1C5C1/9/RNBAKABNR w - - 0 1",
            "4k4/9/9/4P4/9/9/9/9/4p4/4K4 w - - 0 1",
            "3k5/9/9/2P1P4/9/9/9/4p4/9/3K5 w - - 0 1",
            "3k5/9/2r6/4P4/9/9/9/9/2p6/3K1N3 w - - 0 1",
            "r3k3r/4P4/1N7/9/9/9/9/9/9/R3K3R w - - 0 1",
            "3k5/9/3p5/4P4/2P6/6p2/9/2R6/9/3K5 w - - 0 1",
            "4k4/4P4/9/9/9/9/9/9/4p4/4K4 w - - 0 1",
            "4P4/3k5/9/9/9/9/9/9/9/4K4 w - - 0 1",
        )
        for fen in positions:
            with self.subTest(fen=fen):
                position = Position.from_fen(fen)
                mirrored = Position.from_fen(_mirror_fen(fen))
                self.assertEqual(evaluate(mirrored), -evaluate(position))
                self.assertEqual(
                    evaluate_for_side(mirrored),
                    evaluate_for_side(position),
                )


if __name__ == "__main__":
    unittest.main()
