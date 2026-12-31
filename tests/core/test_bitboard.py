import unittest

from chinese_chess.core.layout import (
    ADVISOR,
    BLACK,
    CANNON,
    ELEPHANT,
    HORSE,
    KING,
    PAWN,
    PIECES_PER_SIDE,
    RED,
    ROOK,
    iter_bits,
    parse_square,
    square,
)
from chinese_chess.core.position import Position, START_FEN


class BitboardLayoutTests(unittest.TestCase):
    def test_square_numbering_is_row_major_with_red_at_row_zero(self):
        self.assertEqual(square(0, 0), 0)
        self.assertEqual(square(8, 0), 8)
        self.assertEqual(square(0, 9), 81)
        self.assertEqual(square(8, 9), 89)
        self.assertEqual(parse_square("a0"), 0)
        self.assertEqual(parse_square("i9"), 89)

    def test_initial_position_piece_counts(self):
        position = Position.from_fen(START_FEN)
        expected = {
            KING: 1,
            ADVISOR: 2,
            ELEPHANT: 2,
            HORSE: 2,
            ROOK: 2,
            CANNON: 2,
            PAWN: 5,
        }
        for color in (RED, BLACK):
            for piece, count in expected.items():
                mask = position.pieces[color * PIECES_PER_SIDE + piece]
                self.assertEqual(len(tuple(iter_bits(mask))), count)
        self.assertEqual(position.king_square(RED), parse_square("e0"))
        self.assertEqual(position.king_square(BLACK), parse_square("e9"))

    def test_initial_fen_round_trip(self):
        self.assertEqual(Position.from_fen(START_FEN).fen(), START_FEN)

    def test_common_horse_and_elephant_fen_letters_are_accepted(self):
        ucci = Position.from_fen(START_FEN)
        cpw = Position.from_fen(
            START_FEN.replace("N", "H")
            .replace("n", "h")
            .replace("B", "E")
            .replace("b", "e")
        )
        self.assertEqual(ucci.pieces, cpw.pieces)

    def test_each_bitboard_is_within_90_bits(self):
        position = Position.from_fen(START_FEN)
        self.assertTrue(all(0 <= mask < (1 << 90) for mask in position.pieces))

    def test_zobrist_hash_tracks_moves_captures_and_side(self):
        position = Position.from_fen(START_FEN)
        original_hash = position.zobrist_hash
        self.assertEqual(
            original_hash,
            Position.from_fen(position.fen()).zobrist_hash,
        )

        for move in position.legal_moves():
            undo = position.push(move)
            self.assertEqual(
                position.zobrist_hash,
                Position.from_fen(position.fen()).zobrist_hash,
            )
            position.pop(undo)
            self.assertEqual(position.zobrist_hash, original_hash)

    def test_zobrist_hash_includes_side_to_move(self):
        red = Position.from_fen(START_FEN)
        black = Position.from_fen(START_FEN.replace(" w ", " b "))
        self.assertNotEqual(red.zobrist_hash, black.zobrist_hash)

    def test_null_move_updates_and_restores_position_state(self):
        position = Position.from_fen(START_FEN)
        original_fen = position.fen()
        original_hash = position.zobrist_hash

        undo = position.push_null()
        self.assertEqual(position.side_text, "b")
        self.assertEqual(
            position.zobrist_hash,
            Position.from_fen(position.fen()).zobrist_hash,
        )

        position.pop_null(undo)
        self.assertEqual(position.fen(), original_fen)
        self.assertEqual(position.zobrist_hash, original_hash)

    def test_occupancy_masks_track_moves_captures_and_undos(self):
        position = Position.from_fen(START_FEN)
        expected_red = position._calculate_color_mask(RED)
        expected_black = position._calculate_color_mask(BLACK)

        for move in position.legal_moves():
            undo = position.push(move)
            self.assertEqual(position.color_mask(RED), position._calculate_color_mask(RED))
            self.assertEqual(position.color_mask(BLACK), position._calculate_color_mask(BLACK))
            self.assertEqual(
                position.occupied_mask(),
                position.color_mask(RED) | position.color_mask(BLACK),
            )
            position.pop(undo)
            self.assertEqual(position.color_mask(RED), expected_red)
            self.assertEqual(position.color_mask(BLACK), expected_black)

    def test_piece_lookup_tracks_moves_captures_and_undos(self):
        position = Position.from_fen(
            "5a3/3k5/3aR4/9/5r3/5h3/9/3A1A3/5K3/2EC2E2 w - - 0 1"
        )

        def expected_squares():
            squares = [None] * 90
            for piece, mask in enumerate(position.pieces):
                for square_index in iter_bits(mask):
                    squares[square_index] = piece
            return squares

        original = expected_squares()
        self.assertEqual(position._piece_by_square, original)
        for move in position.legal_moves():
            undo = position.push(move)
            self.assertEqual(position._piece_by_square, expected_squares())
            position.pop(undo)
            self.assertEqual(position._piece_by_square, original)


if __name__ == "__main__":
    unittest.main()
