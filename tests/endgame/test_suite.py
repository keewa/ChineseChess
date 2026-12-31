import unittest

from chinese_chess.core.layout import (
    ADVISOR,
    BLACK,
    BOARD_WIDTH,
    CANNON,
    ELEPHANT,
    HORSE,
    KING,
    PAWN,
    PIECES_PER_SIDE,
    RED,
    ROOK,
)
from chinese_chess.core.position import Position
from chinese_chess.endgame.suite import ENDGAME_CASES


DEFENSE_COUNTS = (
    ("full_defense", 2, 2),
    ("missing_elephant", 2, 1),
    ("missing_advisor", 1, 2),
    ("two_advisors_elephant", 2, 1),
    ("advisor_two_elephants", 1, 2),
    ("two_advisors", 2, 0),
    ("two_elephants", 0, 2),
    ("single_advisor", 1, 0),
    ("single_elephant", 0, 1),
    ("advisor_elephant", 1, 1),
    ("single_horse", 0, 0),
    ("single_cannon", 0, 0),
    ("bare_king", 0, 0),
)
ATTACKER_SUPPORT_COUNTS = (
    ("with_advisor_elephant", 1, 1),
    ("with_advisor", 1, 0),
    ("with_elephant", 0, 1),
)
PAWN_COUNTS = (
    ("three_pawns", 3),
    ("three_high_pawns", 3),
    ("two_high_pawns", 2),
    ("single_high_pawn", 1),
    ("single_low_pawn", 1),
    ("single_bottom_pawn", 1),
    ("single_pawn", 1),
    ("two_bottom_pawns", 2),
    ("two_low_pawns", 2),
    ("two_high_low_pawns", 2),
    ("two_pawns", 2),
)


def _attacker(case):
    return BLACK if case.name.endswith("_black") else RED


def _squares(mask):
    return [
        index
        for index in range(90)
        if mask & (1 << index)
    ]


class EndgameSuiteTests(unittest.TestCase):
    def test_cases_have_unique_names_and_valid_fields(self):
        names = [case.name for case in ENDGAME_CASES]
        self.assertEqual(len(names), len(set(names)))
        for case in ENDGAME_CASES:
            with self.subTest(case=case.name):
                self.assertTrue(case.category)
                self.assertIn(case.expected, ("red", "black", "draw"))
                position = Position.from_fen(case.fen)
                self.assertEqual(
                    position.side,
                    _attacker(case),
                )

    def test_cases_have_sane_material_and_king_placement(self):
        for case in ENDGAME_CASES:
            with self.subTest(case=case.name):
                position = Position.from_fen(case.fen)
                for color in (RED, BLACK):
                    base = color * PIECES_PER_SIDE
                    self.assertEqual(position.pieces[base + KING].bit_count(), 1)
                    king = _squares(position.pieces[base + KING])[0]
                    row = king // BOARD_WIDTH
                    col = king % BOARD_WIDTH
                    if color == RED:
                        self.assertTrue(0 <= row <= 2 and 3 <= col <= 5)
                    else:
                        self.assertTrue(7 <= row <= 9 and 3 <= col <= 5)
                    for piece_type in (ADVISOR, ELEPHANT):
                        self.assertLessEqual(
                            position.pieces[base + piece_type].bit_count(),
                            2,
                        )
                    pawns = position.pieces[base + PAWN].bit_count()
                    self.assertLessEqual(pawns, 5)
                    for square in _squares(position.pieces[base + PAWN]):
                        row = square // BOARD_WIDTH
                        if color == RED:
                            self.assertGreaterEqual(row, 3)
                        else:
                            self.assertLessEqual(row, 6)

    def test_case_names_match_piece_counts(self):
        for case in ENDGAME_CASES:
            with self.subTest(case=case.name):
                position = Position.from_fen(case.fen)
                attacker = _attacker(case)
                defender = attacker ^ 1
                attacker_base = attacker * PIECES_PER_SIDE
                defender_base = defender * PIECES_PER_SIDE
                support_name = case.name.split("_vs_", 1)[0]
                support_markers = [
                    marker
                    for marker, _, _ in ATTACKER_SUPPORT_COUNTS
                    if marker in support_name
                ]
                if support_markers:
                    longest_support = max(
                        len(marker) for marker in support_markers
                    )
                    supports = [
                        (advisors, elephants)
                        for marker, advisors, elephants in ATTACKER_SUPPORT_COUNTS
                        if len(marker) == longest_support and marker in support_name
                    ]
                    self.assertEqual(len(supports), 1)
                    self.assertEqual(
                        position.pieces[attacker_base + ADVISOR].bit_count(),
                        supports[0][0],
                    )
                    self.assertEqual(
                        position.pieces[attacker_base + ELEPHANT].bit_count(),
                        supports[0][1],
                    )
                defense_name = case.name.split("_vs_", 1)[1]
                longest = max(
                    len(marker)
                    for marker, _, _ in DEFENSE_COUNTS
                    if marker in defense_name
                )
                defense_counts = [
                    (advisors, elephants)
                    for marker, advisors, elephants in DEFENSE_COUNTS
                    if len(marker) == longest and marker in defense_name
                ]
                self.assertEqual(len(defense_counts), 1)
                advisors, elephants = defense_counts[0]
                self.assertEqual(
                    position.pieces[defender_base + ADVISOR].bit_count(),
                    advisors,
                )
                self.assertEqual(
                    position.pieces[defender_base + ELEPHANT].bit_count(),
                    elephants,
                )
                if case.name.startswith("rook_"):
                    self.assertEqual(
                        position.pieces[attacker_base + ROOK].bit_count(),
                        1,
                    )
                    for piece_type in (HORSE, CANNON, PAWN, ADVISOR, ELEPHANT):
                        self.assertEqual(
                            position.pieces[attacker_base + piece_type].bit_count(),
                            0,
                        )
                else:
                    self.assertEqual(
                        position.pieces[attacker_base + ROOK].bit_count(),
                        0,
                    )
                    self.assertEqual(
                        position.pieces[attacker_base + HORSE].bit_count(),
                        0,
                    )
                    self.assertEqual(
                        position.pieces[attacker_base + CANNON].bit_count(),
                        0,
                    )
                    expected_pawns = [
                        count
                        for marker, count in PAWN_COUNTS
                        if marker in case.name
                    ]
                    self.assertEqual(len(expected_pawns), 1)
                    self.assertEqual(
                        position.pieces[attacker_base + PAWN].bit_count(),
                        expected_pawns[0],
                    )
                    if "single_pawn_with_advisor" in case.name:
                        self.assertEqual(
                            position.pieces[attacker_base + ADVISOR].bit_count(),
                            1,
                        )
                        self.assertEqual(
                            position.pieces[attacker_base + ELEPHANT].bit_count(),
                            0,
                        )
                    elif "single_pawn_with_elephant" in case.name:
                        self.assertEqual(
                            position.pieces[attacker_base + ADVISOR].bit_count(),
                            0,
                        )
                        self.assertEqual(
                            position.pieces[attacker_base + ELEPHANT].bit_count(),
                            1,
                        )
                    if "single_horse" in case.name:
                        self.assertEqual(
                            position.pieces[defender_base + HORSE].bit_count(),
                            1,
                        )
                    elif "single_cannon" in case.name:
                        self.assertEqual(
                            position.pieces[defender_base + CANNON].bit_count(),
                            1,
                        )

    def test_high_pawn_cases_use_palace_top_rank(self):
        for case in ENDGAME_CASES:
            if "high_pawn" not in case.name:
                continue
            with self.subTest(case=case.name):
                position = Position.from_fen(case.fen)
                attacker = _attacker(case)
                mask = position.pieces[attacker * PIECES_PER_SIDE + PAWN]
                rows = {
                    square // BOARD_WIDTH
                    for square in _squares(mask)
                }
                expected_rows = {7} if attacker == RED else {2}
                self.assertEqual(rows, expected_rows)

    def test_expected_results_match_theoretical_outcomes(self):
        for case in ENDGAME_CASES:
            with self.subTest(case=case.name):
                attacker_name = "red" if _attacker(case) == RED else "black"
                if "full_defense" in case.name and case.category == "单车":
                    self.assertEqual(case.expected, "draw")
                elif "full_defense" in case.name and "two_high_pawns" in case.name:
                    self.assertEqual(case.expected, "draw")
                elif "single_high_pawn_vs_single_advisor" in case.name:
                    self.assertEqual(case.expected, "draw")
                elif "single_bottom_pawn_vs_bare_king" in case.name:
                    self.assertEqual(case.expected, "draw")
                elif "single_pawn_vs_two_advisors" in case.name:
                    self.assertEqual(case.expected, "draw")
                elif "single_pawn_with_" in case.name:
                    self.assertEqual(
                        case.expected,
                        attacker_name if "tactical_win" in case.name else "draw",
                    )
                elif "two_bottom_pawns" in case.name:
                    self.assertEqual(case.expected, "draw")
                elif "vs_advisor_elephant" in case.name and "tactical_win" not in case.name:
                    self.assertEqual(case.expected, "draw")
                elif "two_high_low_pawns_vs_single_cannon" in case.name:
                    self.assertEqual(case.expected, "draw")
                elif "tactical_win" in case.name:
                    self.assertEqual(case.expected, attacker_name)
                else:
                    self.assertEqual(case.expected, attacker_name)


if __name__ == "__main__":
    unittest.main()
