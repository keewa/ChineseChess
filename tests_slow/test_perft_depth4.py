import unittest

from chinese_chess.core.position import Position, START_FEN
from chinese_chess.tools.perft import perft
from tests.perft_cases import ADDITIONAL_CPW_POSITIONS, START_POSITION_COUNTS


class PerftDepth4Tests(unittest.TestCase):
    def test_start_position_depth_four(self):
        position = Position.from_fen(START_FEN)
        self.assertEqual(perft(position, 4), START_POSITION_COUNTS[3])

    def test_cpw_positions_depth_four(self):
        for index, (fen, expected) in enumerate(
            ADDITIONAL_CPW_POSITIONS,
            start=1,
        ):
            with self.subTest(position=index):
                position = Position.from_fen(fen)
                self.assertEqual(perft(position, 4), expected[3])
