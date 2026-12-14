import unittest

from chinese_chess.perft import perft
from chinese_chess.position import Position, START_FEN


CPW_POSITIONS = (
    (
        "rheakaehr/9/1c5c1/p1p1p1p1p/9/9/"
        "P1P1P1P1P/1C5C1/9/RHEAKAEHR w - - 0 1",
        (44, 1920, 79666, 3290240),
    ),
    (
        "r1ea1a3/4kh3/2h1e4/pHp1p1p1p/4c4/6P2/"
        "P1P2R2P/1CcC5/9/2EAKAE2 w - - 0 1",
        (38, 1128, 43929, 1339047),
    ),
    (
        "1ceak4/9/h2a5/2p1p3p/5cp2/2h2H3/"
        "6PCP/3AE4/2C6/3A1K1H1 w - - 0 1",
        (7, 281, 8620, 326201),
    ),
    (
        "5a3/3k5/3aR4/9/5r3/5h3/9/"
        "3A1A3/5K3/2EC2E2 w - - 0 1",
        (25, 424, 9850, 202884),
    ),
    (
        "CRH1k1e2/3ca4/4ea3/9/2hr5/9/9/"
        "4E4/4A4/4KA3 w - - 0 1",
        (28, 516, 14808, 395483),
    ),
    (
        "R1H1k1e2/9/3aea3/9/2hr5/2E6/9/"
        "4E4/4A4/4KA3 w - - 0 1",
        (21, 364, 7626, 162837),
    ),
    (
        "C1hHk4/9/9/9/9/9/h1pp5/E3C4/9/"
        "3A1K3 w - - 0 1",
        (28, 222, 6241, 64971),
    ),
    (
        "4ka3/4a4/9/9/4H4/p8/9/"
        "4C3c/7h1/2EK5 w - - 0 1",
        (23, 345, 8124, 149272),
    ),
    (
        "2e1ka3/9/e3H4/4h4/9/9/9/"
        "4C4/2p6/2EK5 w - - 0 1",
        (21, 195, 3883, 48060),
    ),
    (
        "1C2ka3/9/C1Hae1h2/p3p3p/6p2/9/"
        "P3P3P/3AE4/3p2c2/c1EAK4 w - - 0 1",
        (30, 830, 22787, 649866),
    ),
    (
        "ChH1k1e2/c3a4/4ea3/9/2hr5/9/9/"
        "4C4/4A4/4KA3 w - - 0 1",
        (19, 583, 11714, 376467),
    ),
)


class PerftTests(unittest.TestCase):
    def test_start_position_depths_one_to_four(self):
        expected = (44, 1920, 79666, 3290240)
        for depth, nodes in enumerate(expected, start=1):
            with self.subTest(depth=depth):
                position = Position.from_fen(START_FEN)
                self.assertEqual(perft(position, depth), nodes)

    def test_cpw_standard_positions_depths_one_to_four(self):
        for index, (fen, expected) in enumerate(CPW_POSITIONS, start=1):
            for depth, nodes in enumerate(expected, start=1):
                with self.subTest(position=index, depth=depth):
                    position = Position.from_fen(fen)
                    self.assertEqual(perft(position, depth), nodes)

    def test_black_has_same_initial_branching_count(self):
        position = Position.from_fen(START_FEN.replace(" w ", " b "))
        self.assertEqual(len(position.legal_moves()), 44)


if __name__ == "__main__":
    unittest.main()
