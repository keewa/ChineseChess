import unittest

from chinese_chess.core.position import Position
from chinese_chess.endgame import tablebase
from chinese_chess.search import search
from chinese_chess.tools.endgame_playout import play_case
from chinese_chess.tools.endgame_suite import ENDGAME_CASES, mirror_fen
from chinese_chess.tools.endgame_wdl_gen import build_table

DRAW_FEN = "3ak4/9/4P4/9/9/9/9/9/9/3K5 w - - 0 1"
DRAW_MIRROR_FEN = "3k5/9/9/9/9/9/9/4p4/9/3AK4 b - - 0 1"
WIN_FEN = "5a3/9/3P1k3/9/9/9/9/9/9/3K5 w - - 0 1"
WIN_MIRROR_FEN = "3k5/9/9/9/9/9/9/3p1K3/9/5A3 b - - 0 1"
# Defender to move, error e1d0 loses while e1f0 holds the draw.
DEFENSE_NODE_FEN = "9/9/5k3/9/9/9/9/4p4/4A4/4K4 w - - 15 9"
TWO_ADVISOR_DRAW_FEN = "4ka3/4a4/9/4P4/9/9/9/9/9/4K4 w - - 0 1"
TWO_ADVISOR_WIN_FEN = "3k5/9/3a1a3/4P4/9/9/9/9/9/3K5 w - - 0 1"
BARE_KING_WIN_FEN = "9/5P3/4k4/9/9/9/9/3K5/9/9 w - - 0 1"
BARE_KING_DRAW_FEN = "4P4/3k5/9/9/9/9/9/9/4K4/9 w - - 0 1"


class EndgameTablebaseTests(unittest.TestCase):
    def test_table_file_matches_generator(self):
        self.assertEqual(tablebase.TABLE_PATH.read_bytes(), build_table())

    def test_probe_covers_bare_king_states_in_both_colors(self):
        for fen, expected in (
            (BARE_KING_WIN_FEN, tablebase.ATTACKER_WIN),
            (mirror_fen(BARE_KING_WIN_FEN), tablebase.ATTACKER_WIN),
            (BARE_KING_DRAW_FEN, tablebase.DRAW),
            (mirror_fen(BARE_KING_DRAW_FEN), tablebase.DRAW),
        ):
            with self.subTest(fen=fen):
                self.assertEqual(tablebase.probe(Position.from_fen(fen)), expected)

    def test_probe_known_draw_and_win_positions(self):
        self.assertEqual(
            tablebase.probe(Position.from_fen(DRAW_FEN)), tablebase.DRAW
        )
        self.assertEqual(
            tablebase.probe(Position.from_fen(DRAW_MIRROR_FEN)),
            tablebase.DRAW,
        )
        self.assertEqual(
            tablebase.probe(Position.from_fen(WIN_FEN)),
            tablebase.ATTACKER_WIN,
        )
        self.assertEqual(
            tablebase.probe(Position.from_fen(WIN_MIRROR_FEN)),
            tablebase.ATTACKER_WIN,
        )

    def test_probe_two_advisor_draw_and_win_with_mirrors(self):
        for fen, expected in (
            (TWO_ADVISOR_DRAW_FEN, tablebase.DRAW),
            (mirror_fen(TWO_ADVISOR_DRAW_FEN), tablebase.DRAW),
            (TWO_ADVISOR_WIN_FEN, tablebase.ATTACKER_WIN),
            (mirror_fen(TWO_ADVISOR_WIN_FEN), tablebase.ATTACKER_WIN),
        ):
            with self.subTest(fen=fen):
                self.assertEqual(tablebase.probe(Position.from_fen(fen)), expected)

    def test_two_advisor_moves_stay_covered_when_an_advisor_is_captured(self):
        for fen in (TWO_ADVISOR_WIN_FEN, mirror_fen(TWO_ADVISOR_WIN_FEN)):
            position = Position.from_fen(fen)
            for move in position.legal_moves():
                child = Position.from_fen(position.fen())
                child.push(move)
                with self.subTest(fen=fen, move=move.coordinate()):
                    self.assertIsNotNone(tablebase.probe(child))

    def test_probe_ignores_positions_outside_the_class(self):
        for fen in (
            "3akb3/9/4P4/9/9/9/9/9/9/4K4 w - - 0 1",
            "4k4/9/3PP4/9/9/9/9/9/9/4K4 w - - 0 1",
            "3ak4/9/9/9/R8/9/9/9/9/3K5 w - - 0 1",
        ):
            with self.subTest(fen=fen):
                self.assertIsNone(
                    tablebase.probe(Position.from_fen(fen))
                )

    def test_tablebase_keeps_a_found_mate_in_its_own_class(self):
        position = Position.from_fen("9/5P3/4k4/9/9/9/9/3K5/9/9 w - - 0 1")
        for coordinate in (
            "d2d1", "e7f7", "f8e8", "f7e7", "e8d8", "e7f7",
        ):
            move = next(
                move
                for move in position.legal_moves()
                if move.coordinate() == coordinate
            )
            position.push(move)
        result = search(position, 8, backend="native")
        self.assertIsNotNone(result.mate_plies)
        self.assertGreater(result.score, 0)

    def test_bottom_pawn_vs_bare_king_has_no_forced_mate(self):
        for name in (
            "single_bottom_pawn_vs_bare_king",
            "single_bottom_pawn_vs_bare_king_black",
        ):
            case = next(
                case for case in ENDGAME_CASES if case.name == name
            )
            result = search(Position.from_fen(case.fen), 8, backend="native")
            with self.subTest(case=name):
                self.assertIsNone(result.mate_plies)

    def test_defender_holds_draw_in_playout(self):
        case = next(
            case
            for case in ENDGAME_CASES
            if case.name == "single_high_pawn_vs_single_advisor_black"
        )
        result = play_case(case, 8, backend="native", max_plies=60)
        self.assertTrue(result.passed, result)

    def test_two_advisor_cases_pass_in_playout(self):
        for name in (
            "single_pawn_vs_two_advisors",
            "single_pawn_vs_two_advisors_black",
            "single_pawn_tactical_win_vs_two_advisors",
            "single_pawn_tactical_win_vs_two_advisors_black",
        ):
            case = next(case for case in ENDGAME_CASES if case.name == name)
            with self.subTest(case=name):
                result = play_case(case, 8, backend="native")
                self.assertTrue(result.passed, result)


if __name__ == "__main__":
    unittest.main()
