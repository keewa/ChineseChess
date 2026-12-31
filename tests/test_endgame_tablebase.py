import unittest

from chinese_chess.core.position import Position
from chinese_chess.endgame import tablebase
from chinese_chess.search import search
from chinese_chess.tools.endgame_playout import play_case
from chinese_chess.tools.endgame_suite import ENDGAME_CASES
from chinese_chess.tools.endgame_wdl_gen import build_table

DRAW_FEN = "3ak4/9/4P4/9/9/9/9/9/9/3K5 w - - 0 1"
DRAW_MIRROR_FEN = "3k5/9/9/9/9/9/9/4p4/9/3AK4 b - - 0 1"
WIN_FEN = "5a3/9/3P1k3/9/9/9/9/9/9/3K5 w - - 0 1"
WIN_MIRROR_FEN = "3k5/9/9/9/9/9/9/3p1K3/9/5A3 b - - 0 1"
# Defender to move, error e1d0 loses while e1f0 holds the draw.
DEFENSE_NODE_FEN = "9/9/5k3/9/9/9/9/4p4/4A4/4K4 w - - 15 9"


class EndgameTablebaseTests(unittest.TestCase):
    def test_table_file_matches_generator(self):
        self.assertEqual(tablebase.TABLE_PATH.read_bytes(), build_table())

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

    def test_probe_ignores_positions_outside_the_class(self):
        for fen in (
            "3aka3/9/4P4/9/9/9/9/9/9/4K4 w - - 0 1",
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


if __name__ == "__main__":
    unittest.main()
