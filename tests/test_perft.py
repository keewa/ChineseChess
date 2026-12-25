import unittest

from chinese_chess.tools.perft import perft
from chinese_chess.core.position import Position, START_FEN
from tests.perft_cases import ADDITIONAL_CPW_POSITIONS, START_POSITION_COUNTS


class PerftTests(unittest.TestCase):
    def test_start_position_depths_one_to_three(self):
        for depth, nodes in enumerate(START_POSITION_COUNTS[:3], start=1):
            with self.subTest(depth=depth):
                position = Position.from_fen(START_FEN)
                self.assertEqual(perft(position, depth), nodes)

    def test_cpw_positions_depths_one_to_three(self):
        for index, (fen, expected) in enumerate(
            ADDITIONAL_CPW_POSITIONS,
            start=1,
        ):
            for depth, nodes in enumerate(expected[:3], start=1):
                with self.subTest(position=index, depth=depth):
                    position = Position.from_fen(fen)
                    self.assertEqual(perft(position, depth), nodes)

    def test_black_has_same_initial_branching_count(self):
        position = Position.from_fen(START_FEN.replace(" w ", " b "))
        self.assertEqual(len(position.legal_moves()), 44)
