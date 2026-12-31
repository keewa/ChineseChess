import unittest

from chinese_chess.core.position import Position


def move_names_from(position, source):
    return sorted(
        move.coordinate()[2:]
        for move in position.legal_moves()
        if move.coordinate().startswith(source)
    )


class MoveGenerationTests(unittest.TestCase):
    def test_initial_position_has_44_legal_moves(self):
        position = Position.from_fen(
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/"
            "P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"
        )
        before = position.fen()
        moves = position.legal_moves()
        self.assertEqual(len(moves), 44)
        self.assertEqual(len({move.coordinate() for move in moves}), 44)
        self.assertEqual(position.fen(), before)

    def test_flying_general_forbids_king_move_onto_open_file(self):
        position = Position.from_fen(
            "5k3/9/9/9/9/9/9/9/9/4K4 w - - 0 1"
        )
        self.assertEqual(move_names_from(position, "e0"), ["d0", "e1"])

    def test_rook_cannot_expose_own_king(self):
        position = Position.from_fen(
            "4rk3/9/9/9/4R4/9/9/9/9/4K4 w - - 0 1"
        )
        rook_moves = move_names_from(position, "e5")
        self.assertIn("e4", rook_moves)
        self.assertNotIn("d5", rook_moves)

    def test_king_is_never_captured(self):
        position = Position.from_fen(
            "4k4/4R4/9/9/9/9/9/9/9/3K5 w - - 0 1"
        )
        self.assertNotIn(
            "e8e9",
            {move.coordinate() for move in position.legal_moves()},
        )

    def test_red_pawn_moves_forward_then_sideways_after_river(self):
        before = Position.from_fen(
            "5k3/9/9/9/9/4P4/9/9/9/4K4 w - - 0 1"
        )
        after = Position.from_fen(
            "5k3/9/9/9/4P4/9/9/9/9/4K4 w - - 0 1"
        )
        self.assertEqual(move_names_from(before, "e4"), ["e5"])
        self.assertEqual(move_names_from(after, "e5"), ["d5", "e6", "f5"])

    def test_capture_generation_matches_legal_capture_moves(self):
        position = Position.from_fen(
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/"
            "P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"
        )
        expected_pseudo_captures = {
            move
            for move in position.pseudo_legal_moves()
            if position.piece_at(move.to_square) is not None
        }
        legal_captures = {
            move
            for move in position.legal_moves()
            if position.piece_at(move.to_square) is not None
        }
        pseudo_captures = set(position.pseudo_legal_capture_moves())
        self.assertEqual(pseudo_captures, expected_pseudo_captures)
        self.assertTrue(legal_captures)
        self.assertTrue(legal_captures <= pseudo_captures)


if __name__ == "__main__":
    unittest.main()
