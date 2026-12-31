import unittest

from chinese_chess.core.position import Position
from chinese_chess.endgame import strategy_cards
from chinese_chess.endgame.suite import mirror_fen


TWO_PAWNS_WIN = "4k4/2P1a4/4b4/3P5/6b2/9/9/9/9/4K4 w - - 0 1"


class StrategyCardTests(unittest.TestCase):
    def test_every_card_names_a_legal_move(self):
        table = strategy_cards.cards()
        self.assertTrue(table)
        for (board, side), (source, target) in table.items():
            fen = "{} {} - - 0 1".format(board, "w" if side == 0 else "b")
            position = Position.from_fen(fen)
            moves = {
                (move.from_square, move.to_square)
                for move in position.legal_moves()
            }
            with self.subTest(fen=fen, move=(source, target)):
                self.assertIn((source, target), moves)

    def test_cards_apply_to_both_colors(self):
        red = Position.from_fen(TWO_PAWNS_WIN)
        black = Position.from_fen(mirror_fen(TWO_PAWNS_WIN))
        red_move = strategy_cards.card_move(red)
        black_move = strategy_cards.card_move(black)
        self.assertIsNotNone(red_move)
        self.assertIsNotNone(black_move)

        def flip(square):
            return (9 - square // 9) * 9 + square % 9

        self.assertEqual(black_move.from_square, flip(red_move.from_square))
        self.assertEqual(black_move.to_square, flip(red_move.to_square))

    def test_unknown_position_does_not_claim_a_move(self):
        initial = Position.from_fen(
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"
        )
        self.assertIsNone(strategy_cards.card_move(initial))


if __name__ == "__main__":
    unittest.main()
