import unittest

from chinese_chess.core.evaluation import (
    MAJOR_PHASE_VALUES,
    PAWN_ENDGAME_TABLE,
    PAWN_MIDGAME_TABLE,
    PALACE_BLOCKER_PENALTY,
    PHASE_MAX_WEIGHT,
    PIECE_VALUES,
    _cannon_phase_adjustment,
    _palace_blocker_adjustment,
    _palace_blocker_count,
    _remaining_major_score,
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

    def test_palace_blockers_count_orthogonal_attackers_only(self):
        blockers = Position.from_fen(
            "4k4/9/9/9/9/9/9/9/4N4/3RKC3 w - - 0 1"
        )
        self.assertEqual(_palace_blocker_count(blockers, RED), 3)
        self.assertEqual(_palace_blocker_count(blockers, BLACK), 0)
        self.assertEqual(PALACE_BLOCKER_PENALTY, 30)

        advisors = Position.from_fen(
            "4k4/9/9/9/9/9/9/9/9/3AKA3 w - - 0 1"
        )
        self.assertEqual(_palace_blocker_count(advisors, RED), 0)

        diagonal = Position.from_fen(
            "4k4/9/9/9/9/9/9/9/3N5/4K4 w - - 0 1"
        )
        self.assertEqual(_palace_blocker_count(diagonal, RED), 0)

    def test_palace_blocker_penalty_fades_only_in_endgame(self):
        full = Position.from_fen(
            "r3k4/9/9/9/9/9/9/9/4N4/3RKC3 w - - 0 1"
        )
        partial = Position.from_fen(
            "4k4/9/9/9/9/9/9/9/4N4/3RKC3 w - - 0 1"
        )
        self.assertEqual(_remaining_major_score(full), 265)
        self.assertEqual(_remaining_major_score(partial), 175)
        self.assertEqual(_palace_blocker_adjustment(full, 265), -90)
        self.assertEqual(_palace_blocker_adjustment(partial, 175), -65)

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
                for row_index in (0, 1, 2):
                    self.assertEqual(set(table[row_index]), {base})

    def test_pawn_columns_rise_towards_the_middle_file(self):
        for table in (PAWN_MIDGAME_TABLE, PAWN_ENDGAME_TABLE):
            with self.subTest(table=table):
                for row_index in range(3, BOARD_HEIGHT):
                    row = table[row_index]
                    for col in range(BOARD_WIDTH // 2):
                        self.assertLess(row[col], row[col + 1])

    def test_pawn_tables_rise_to_palace_top_then_settle(self):
        top_row = BOARD_HEIGHT - 3
        palace_row = BOARD_HEIGHT - 2
        center_col = BOARD_WIDTH // 2
        for table in (PAWN_MIDGAME_TABLE, PAWN_ENDGAME_TABLE):
            with self.subTest(table=table):
                for row_index in range(3, top_row):
                    for col in range(BOARD_WIDTH):
                        self.assertLess(
                            table[row_index][col],
                            table[row_index + 1][col],
                        )
                for col in range(BOARD_WIDTH):
                    self.assertLessEqual(
                        table[palace_row][col],
                        table[top_row][col],
                    )
                    self.assertLessEqual(
                        table[BOARD_HEIGHT - 1][col],
                        table[3][col],
                    )
                self.assertEqual(
                    table[top_row][center_col],
                    max(value for row in table for value in row),
                )
        peak = PAWN_ENDGAME_TABLE[top_row][center_col]
        self.assertGreater(peak, PIECE_VALUES[ADVISOR])
        self.assertGreater(peak, PIECE_VALUES[ELEPHANT])
        for row_index in range(4, BOARD_HEIGHT):
            for col in range(BOARD_WIDTH):
                self.assertGreaterEqual(
                    PAWN_ENDGAME_TABLE[row_index][col],
                    PAWN_MIDGAME_TABLE[row_index][col],
                )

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
            "r3k4/9/9/9/9/9/4P4/9/9/R3K4 w - - 0 1",
            "r3k4/4P4/9/9/9/9/9/9/9/R3K4 w - - 0 1",
        )
        endgame_difference = difference(
            "4k4/9/9/9/9/9/4P4/9/9/4K4 w - - 0 1",
            "4k4/4P4/9/9/9/9/9/9/9/4K4 w - - 0 1",
        )
        self.assertGreater(midgame_difference, 0)
        self.assertGreater(intermediate_difference, midgame_difference)
        self.assertGreater(endgame_difference, intermediate_difference)

    def test_group_bonuses_keep_endgame_material_order(self):
        rook_against_full = evaluate(
            Position.from_fen(
                "2bakab2/9/9/9/9/9/9/9/9/R3K4 w - - 0 1"
            )
        )
        rook_against_missing = evaluate(
            Position.from_fen(
                "2baka3/9/9/9/9/9/9/9/9/R3K4 w - - 0 1"
            )
        )
        three_high_pawns = evaluate(
            Position.from_fen(
                "2bakab2/9/3PPP3/9/9/9/9/9/9/4K4 w - - 0 1"
            )
        )
        three_palace_pawns = evaluate(
            Position.from_fen(
                "2bakab2/3PPP3/9/9/9/9/9/9/9/4K4 w - - 0 1"
            )
        )
        two_high_pawns = evaluate(
            Position.from_fen(
                "2bakab2/3P1P3/9/9/9/9/9/9/9/4K4 w - - 0 1"
            )
        )
        self.assertGreater(rook_against_missing, rook_against_full)
        self.assertGreater(rook_against_missing, 0)
        self.assertGreater(three_high_pawns, 0)
        self.assertLess(three_palace_pawns, 0)
        self.assertLess(two_high_pawns, 0)

    def test_defense_pair_bonus_grows_when_material_drops(self):
        def loss_of_advisor(full_fen, missing_fen):
            full = evaluate(Position.from_fen(full_fen))
            missing = evaluate(Position.from_fen(missing_fen))
            self.assertGreater(missing, full)
            return missing - full

        midgame_loss = loss_of_advisor(
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/"
            "P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1",
            "rnbak1bnr/9/1c5c1/p1p1p1p1p/9/9/"
            "P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1",
        )
        endgame_loss = loss_of_advisor(
            "2bakab2/9/9/9/9/9/9/9/9/4K4 w - - 0 1",
            "2baka3/9/9/9/9/9/9/9/9/4K4 w - - 0 1",
        )
        self.assertGreater(endgame_loss, midgame_loss)

    def test_pawn_group_and_defense_bonuses_do_not_stack(self):
        from chinese_chess.core.evaluation import (
            ADVISOR_PAIR_BONUS,
            ELEPHANT_PAIR_BONUS,
            FULL_DEFENSE_BONUS,
            PAWN_GROUP_BONUS,
            _side_group_bonus,
        )

        both = Position.from_fen(
            "4k4/9/9/9/P3P1P1P/9/9/9/9/2BAKAB2 w - - 0 1"
        )
        defense_only = Position.from_fen(
            "4k4/9/9/9/9/9/9/9/9/2BAKAB2 w - - 0 1"
        )
        defense_bonus = (
            ADVISOR_PAIR_BONUS
            + ELEPHANT_PAIR_BONUS
            + FULL_DEFENSE_BONUS
        )
        pawn_bonus = PAWN_GROUP_BONUS[both.pieces[PAWN].bit_count()]
        self.assertGreater(pawn_bonus, defense_bonus)
        self.assertEqual(_side_group_bonus(both, RED), pawn_bonus)
        self.assertEqual(
            _side_group_bonus(defense_only, RED),
            defense_bonus,
        )
        self.assertLess(
            _side_group_bonus(both, RED),
            pawn_bonus + defense_bonus,
        )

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
            "2bakab2/9/3PPP3/9/9/9/9/9/9/4K4 w - - 0 1",
            "2baka3/3P1P3/9/9/9/9/9/9/9/4K4 w - - 0 1",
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
