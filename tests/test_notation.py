import unittest

from chinese_chess.core.layout import BLACK, RED
from chinese_chess.core.notation import translate_move, translate_move_sequence
from chinese_chess.core.position import Position, START_FEN


class ChineseNotationTests(unittest.TestCase):
    def test_common_opening_moves(self):
        position = Position.from_fen(START_FEN)
        cases = {
            "h2e2": "炮二平五",
            "b0c2": "马八进七",
            "a3a4": "兵九进一",
            "b2b6": "炮八进四",
            "i9i8": "车9进1",
            "h9g7": "马8进7",
            "b7e7": "炮2平5",
            "a6a5": "卒1进1",
        }
        for coordinate, expected in cases.items():
            with self.subTest(coordinate=coordinate):
                self.assertEqual(translate_move(position, coordinate).text, expected)

    def test_pv_is_translated_against_each_successive_position(self):
        position = Position.from_fen(START_FEN)
        pv = translate_move_sequence(
            position,
            ("h2e2", "h9g7", "b0c2", "b9c7"),
        )
        self.assertEqual(
            [move.text for move in pv],
            ["炮二平五", "马8进7", "马八进七", "马2进3"],
        )
        self.assertEqual(
            [move.side for move in pv],
            [RED, BLACK, RED, BLACK],
        )

    def test_invalid_move_falls_back_to_coordinate(self):
        position = Position.from_fen(START_FEN)
        self.assertEqual(translate_move(position, "z0a9").text, "z0a9")

    def test_same_file_rooks_use_front_and_back_prefixes(self):
        position = Position.from_fen(
            "r3k4/9/9/9/9/r8/9/9/9/4K4 w - - 0 1"
        )
        self.assertEqual(translate_move(position, "a4a5").text, "前车退1")
        self.assertEqual(translate_move(position, "a9a8").text, "后车进1")

    def test_same_file_pawns_are_disambiguated(self):
        three_pawns = Position.from_fen(
            "4k4/9/9/9/P8/P8/P8/9/9/4K4 w - - 0 1"
        )
        self.assertEqual(
            translate_move(three_pawns, "a3a4").text,
            "后兵进一",
        )
        self.assertEqual(
            translate_move(three_pawns, "a4b4").text,
            "中兵平八",
        )

        four_pawns = Position.from_fen(
            "4k4/9/9/P8/P8/P8/P8/9/9/4K4 w - - 0 1"
        )
        self.assertEqual(
            translate_move(four_pawns, "a3a4").text,
            "四兵进一",
        )


if __name__ == "__main__":
    unittest.main()
