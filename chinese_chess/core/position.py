from __future__ import annotations

import random
from typing import List, NamedTuple, Optional, Tuple

from chinese_chess.core.layout import (
    ADVISOR,
    ADVISOR_ATTACKERS,
    ADVISOR_TARGETS,
    BLACK,
    BOARD_HEIGHT,
    BOARD_WIDTH,
    CANNON,
    CHAR_TO_PIECE,
    ELEPHANT,
    ELEPHANT_ATTACKERS,
    ELEPHANT_TARGETS,
    FILE_NAMES,
    HORSE,
    HORSE_ATTACKERS,
    HORSE_TARGETS,
    KING,
    KING_ATTACKERS,
    KING_TARGETS,
    PAWN,
    PAWN_ATTACKERS,
    PAWN_TARGETS,
    PIECE_SYMBOLS,
    PIECE_TYPE_COUNT,
    PIECES_PER_SIDE,
    RAYS,
    RED,
    ROOK,
    SQUARE_COUNT,
    iter_bits,
    square,
    square_name,
)

START_FEN = (
    "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/"
    "P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"
)
ZOBRIST_SEED = 0x4348455353
ZOBRIST_RANDOM = random.Random(ZOBRIST_SEED)
ZOBRIST_PIECE_KEYS = tuple(
    tuple(ZOBRIST_RANDOM.getrandbits(64) for _ in range(SQUARE_COUNT))
    for _ in range(PIECE_TYPE_COUNT)
)
ZOBRIST_SIDE_KEY = ZOBRIST_RANDOM.getrandbits(64)


class Move(NamedTuple):
    from_square: int
    to_square: int
    piece: int

    def coordinate(self) -> str:
        return square_name(self.from_square) + square_name(self.to_square)


class Position:
    __slots__ = (
        "pieces",
        "side",
        "halfmove_clock",
        "fullmove_number",
        "zobrist_hash",
        "color_masks",
        "all_occupied",
        "_piece_by_square",
    )

    def __init__(
        self,
        pieces: List[int],
        side: int,
        halfmove_clock: int = 0,
        fullmove_number: int = 1,
    ) -> None:
        if len(pieces) != PIECE_TYPE_COUNT:
            raise ValueError("position requires 14 piece bitboards")
        if side not in (RED, BLACK):
            raise ValueError("invalid side to move")
        self.pieces = list(pieces)
        self.side = side
        self.halfmove_clock = halfmove_clock
        self.fullmove_number = fullmove_number
        self.color_masks = [
            self._calculate_color_mask(color) for color in (RED, BLACK)
        ]
        self.all_occupied = self.color_masks[RED] | self.color_masks[BLACK]
        self.zobrist_hash = self._calculate_zobrist_hash()
        self._piece_by_square: List[Optional[int]] = [None] * SQUARE_COUNT
        for piece, mask in enumerate(self.pieces):
            for square_index in iter_bits(mask):
                self._piece_by_square[square_index] = piece

    def _calculate_color_mask(self, color: int) -> int:
        start = color * PIECES_PER_SIDE
        mask = 0
        for piece in self.pieces[start : start + PIECES_PER_SIDE]:
            mask |= piece
        return mask

    def _calculate_zobrist_hash(self) -> int:
        hash_value = ZOBRIST_SIDE_KEY if self.side == BLACK else 0
        for piece, mask in enumerate(self.pieces):
            for square_index in iter_bits(mask):
                hash_value ^= ZOBRIST_PIECE_KEYS[piece][square_index]
        return hash_value

    @classmethod
    def from_fen(cls, fen: str) -> "Position":
        fields = fen.split()
        if len(fields) != 6:
            raise ValueError("FEN must contain 6 fields")
        ranks, side_text, castling, en_passant, halfmove_text, fullmove_text = fields
        if castling != "-" or en_passant != "-":
            raise ValueError("xiangqi FEN only supports '-' in fields 3 and 4")
        if side_text not in ("w", "b"):
            raise ValueError("invalid side to move in FEN")

        ranks = ranks.split("/")
        if len(ranks) != BOARD_HEIGHT:
            raise ValueError("FEN must contain 10 ranks")

        pieces = [0] * PIECE_TYPE_COUNT
        for fen_rank, rank_text in enumerate(ranks):
            row = BOARD_HEIGHT - 1 - fen_rank
            col = 0
            for char in rank_text:
                if char.isdigit():
                    col += int(char)
                elif char in CHAR_TO_PIECE:
                    if col >= BOARD_WIDTH:
                        raise ValueError("FEN rank is wider than 9 files")
                    piece = CHAR_TO_PIECE[char]
                    pieces[piece] |= 1 << square(col, row)
                    col += 1
                else:
                    raise ValueError("invalid FEN piece: {!r}".format(char))
                if col > BOARD_WIDTH:
                    raise ValueError("FEN rank is wider than 9 files")
            if col != BOARD_WIDTH:
                raise ValueError("each FEN rank must contain 9 squares")

        for color in (RED, BLACK):
            king_mask = pieces[color * PIECES_PER_SIDE + KING]
            if not king_mask or king_mask & (king_mask - 1):
                raise ValueError("FEN must contain exactly one king per side")

        try:
            halfmove_clock = int(halfmove_text)
            fullmove_number = int(fullmove_text)
        except ValueError as exc:
            raise ValueError("invalid FEN move counters") from exc
        if halfmove_clock < 0 or fullmove_number < 1:
            raise ValueError("invalid FEN move counters")

        return cls(
            pieces,
            RED if side_text == "w" else BLACK,
            halfmove_clock,
            fullmove_number,
        )

    @property
    def side_text(self) -> str:
        return "w" if self.side == RED else "b"

    def fen(self) -> str:
        ranks = []
        for row in range(BOARD_HEIGHT - 1, -1, -1):
            rank = []
            empty = 0
            for col in range(BOARD_WIDTH):
                piece = self.piece_at(square(col, row))
                if piece is None:
                    empty += 1
                    continue
                if empty:
                    rank.append(str(empty))
                    empty = 0
                rank.append(PIECE_SYMBOLS[piece])
            if empty:
                rank.append(str(empty))
            ranks.append("".join(rank))
        return "{} {} - - {} {}".format(
            "/".join(ranks),
            self.side_text,
            self.halfmove_clock,
            self.fullmove_number,
        )

    def color_mask(self, color: int) -> int:
        return self.color_masks[color]

    def occupied_mask(self) -> int:
        return self.all_occupied

    def piece_at(self, index: int) -> Optional[int]:
        return self._piece_by_square[index]

    def king_square(self, color: int) -> int:
        mask = self.pieces[color * PIECES_PER_SIDE + KING]
        if not mask or mask & (mask - 1):
            raise ValueError("position must contain exactly one king per side")
        return mask.bit_length() - 1

    def is_in_check(self, color: int) -> bool:
        king = self.king_square(color)
        if self._is_attacked(king, color ^ 1):
            return True

        enemy_king = self.king_square(color ^ 1)
        king_row, king_col = divmod(king, BOARD_WIDTH)
        enemy_row, enemy_col = divmod(enemy_king, BOARD_WIDTH)
        if king_col != enemy_col:
            return False
        low_row = min(king_row, enemy_row) + 1
        high_row = max(king_row, enemy_row)
        between = 0
        for row in range(low_row, high_row):
            between |= 1 << square(king_col, row)
        return not bool(between & self.occupied_mask())

    def _is_attacked(self, target: int, by_color: int) -> bool:
        base = by_color * PIECES_PER_SIDE
        occupied = self.occupied_mask()
        target_bit = 1 << target

        if PAWN_ATTACKERS[by_color][target] & self.pieces[base + PAWN]:
            return True
        if KING_ATTACKERS[by_color][target] & self.pieces[base + KING]:
            return True
        if ADVISOR_ATTACKERS[by_color][target] & self.pieces[base + ADVISOR]:
            return True

        for source, blocker in ELEPHANT_ATTACKERS[by_color][target]:
            if self.pieces[base + ELEPHANT] & (1 << source):
                if not occupied & (1 << blocker):
                    return True

        for source, blocker in HORSE_ATTACKERS[by_color][target]:
            if self.pieces[base + HORSE] & (1 << source):
                if not occupied & (1 << blocker):
                    return True

        for ray in RAYS[target]:
            first_blocker: Optional[int] = None
            for index in ray:
                bit = 1 << index
                if not occupied & bit:
                    continue
                if first_blocker is None:
                    if self.pieces[base + ROOK] & bit:
                        return True
                    first_blocker = index
                    continue
                if self.pieces[base + CANNON] & bit:
                    return True
                break

        return False

    def pseudo_legal_moves(self) -> List[Move]:
        own = self.color_mask(self.side)
        enemy = self.color_mask(self.side ^ 1)
        occupied = own | enemy
        moves: List[Move] = []
        base = self.side * PIECES_PER_SIDE

        for source in iter_bits(self.pieces[base + KING]):
            targets = KING_TARGETS[self.side][source] & ~own
            for target in iter_bits(targets):
                moves.append(Move(source, target, base + KING))

        for source in iter_bits(self.pieces[base + ADVISOR]):
            targets = ADVISOR_TARGETS[self.side][source] & ~own
            for target in iter_bits(targets):
                moves.append(Move(source, target, base + ADVISOR))

        for source in iter_bits(self.pieces[base + ELEPHANT]):
            for target, eye in ELEPHANT_TARGETS[self.side][source]:
                if not occupied & (1 << eye) and not own & (1 << target):
                    moves.append(Move(source, target, base + ELEPHANT))

        for source in iter_bits(self.pieces[base + HORSE]):
            for target, leg in HORSE_TARGETS[self.side][source]:
                if not occupied & (1 << leg) and not own & (1 << target):
                    moves.append(Move(source, target, base + HORSE))

        for source in iter_bits(self.pieces[base + PAWN]):
            targets = PAWN_TARGETS[self.side][source] & ~own
            for target in iter_bits(targets):
                moves.append(Move(source, target, base + PAWN))

        for source in iter_bits(self.pieces[base + ROOK]):
            for ray in RAYS[source]:
                for target in ray:
                    bit = 1 << target
                    if not occupied & bit:
                        moves.append(Move(source, target, base + ROOK))
                        continue
                    if enemy & bit:
                        moves.append(Move(source, target, base + ROOK))
                    break

        for source in iter_bits(self.pieces[base + CANNON]):
            for ray in RAYS[source]:
                screen_found = False
                for target in ray:
                    bit = 1 << target
                    if not screen_found:
                        if not occupied & bit:
                            moves.append(Move(source, target, base + CANNON))
                        else:
                            screen_found = True
                        continue
                    if occupied & bit:
                        if enemy & bit:
                            moves.append(Move(source, target, base + CANNON))
                        break

        return moves

    def pseudo_legal_capture_moves(self) -> List[Move]:
        enemy = self.color_mask(self.side ^ 1)
        occupied = self.color_mask(self.side) | enemy
        moves: List[Move] = []
        base = self.side * PIECES_PER_SIDE

        for source in iter_bits(self.pieces[base + KING]):
            targets = KING_TARGETS[self.side][source] & enemy
            for target in iter_bits(targets):
                moves.append(Move(source, target, base + KING))

        for source in iter_bits(self.pieces[base + ADVISOR]):
            targets = ADVISOR_TARGETS[self.side][source] & enemy
            for target in iter_bits(targets):
                moves.append(Move(source, target, base + ADVISOR))

        for source in iter_bits(self.pieces[base + ELEPHANT]):
            for target, eye in ELEPHANT_TARGETS[self.side][source]:
                if (
                    enemy & (1 << target)
                    and not occupied & (1 << eye)
                ):
                    moves.append(Move(source, target, base + ELEPHANT))

        for source in iter_bits(self.pieces[base + HORSE]):
            for target, leg in HORSE_TARGETS[self.side][source]:
                if (
                    enemy & (1 << target)
                    and not occupied & (1 << leg)
                ):
                    moves.append(Move(source, target, base + HORSE))

        for source in iter_bits(self.pieces[base + PAWN]):
            targets = PAWN_TARGETS[self.side][source] & enemy
            for target in iter_bits(targets):
                moves.append(Move(source, target, base + PAWN))

        for source in iter_bits(self.pieces[base + ROOK]):
            for ray in RAYS[source]:
                for target in ray:
                    bit = 1 << target
                    if not occupied & bit:
                        continue
                    if enemy & bit:
                        moves.append(Move(source, target, base + ROOK))
                    break

        for source in iter_bits(self.pieces[base + CANNON]):
            for ray in RAYS[source]:
                screen_found = False
                for target in ray:
                    bit = 1 << target
                    if not screen_found:
                        if occupied & bit:
                            screen_found = True
                        continue
                    if occupied & bit:
                        if enemy & bit:
                            moves.append(Move(source, target, base + CANNON))
                        break

        return moves

    def legal_moves(self) -> List[Move]:
        moving_color = self.side
        enemy_king = 1 << self.king_square(moving_color ^ 1)
        legal = []
        for move in self.pseudo_legal_moves():
            if enemy_king & (1 << move.to_square):
                continue
            undo = self.push(move)
            if not self.is_in_check(moving_color):
                legal.append(move)
            self.pop(undo)
        return legal

    def push(
        self,
        move: Move,
    ) -> Tuple[Move, Optional[int], int, int, int, int]:
        from_bit = 1 << move.from_square
        to_bit = 1 << move.to_square
        if not self.pieces[move.piece] & from_bit:
            raise ValueError("move piece is not on its source square")
        if self.color_mask(self.side ^ 1) & from_bit:
            raise ValueError("cannot move an opponent piece")

        captured = self._piece_by_square[move.to_square]
        if captured is not None:
            if captured // PIECES_PER_SIDE == self.side:
                raise ValueError("cannot capture a friendly piece")
            if captured % PIECES_PER_SIDE == KING:
                raise ValueError("cannot capture the king")
            self.pieces[captured] &= ~to_bit

        undo = (
            move,
            captured,
            self.side,
            self.halfmove_clock,
            self.fullmove_number,
            self.zobrist_hash,
        )
        self.pieces[move.piece] &= ~from_bit
        self.pieces[move.piece] |= to_bit
        self._piece_by_square[move.from_square] = None
        self._piece_by_square[move.to_square] = move.piece
        moving_color = self.side
        self.color_masks[moving_color] = (
            self.color_masks[moving_color] & ~from_bit
        ) | to_bit
        self.all_occupied = (self.all_occupied & ~from_bit) | to_bit
        if captured is not None:
            self.color_masks[self.side ^ 1] &= ~to_bit
        self.zobrist_hash ^= (
            ZOBRIST_PIECE_KEYS[move.piece][move.from_square]
            ^ ZOBRIST_PIECE_KEYS[move.piece][move.to_square]
            ^ ZOBRIST_SIDE_KEY
        )
        if captured is not None:
            self.zobrist_hash ^= ZOBRIST_PIECE_KEYS[captured][move.to_square]

        if captured is not None or move.piece % PIECES_PER_SIDE == PAWN:
            self.halfmove_clock = 0
        else:
            self.halfmove_clock += 1
        if self.side == BLACK:
            self.fullmove_number += 1
        self.side ^= 1
        return undo

    def pop(self, undo: Tuple[Move, Optional[int], int, int, int, int]) -> None:
        (
            move,
            captured,
            self.side,
            self.halfmove_clock,
            self.fullmove_number,
            self.zobrist_hash,
        ) = undo
        from_bit = 1 << move.from_square
        to_bit = 1 << move.to_square
        self.pieces[move.piece] &= ~to_bit
        self.pieces[move.piece] |= from_bit
        self._piece_by_square[move.from_square] = move.piece
        self._piece_by_square[move.to_square] = captured
        self.color_masks[self.side] = (
            self.color_masks[self.side] & ~to_bit
        ) | from_bit
        self.all_occupied = (self.all_occupied & ~to_bit) | from_bit
        if captured is not None:
            self.pieces[captured] |= to_bit
            self.color_masks[self.side ^ 1] |= to_bit
            self.all_occupied |= to_bit

    def push_null(self) -> Tuple[int, int, int, int]:
        undo = (
            self.side,
            self.halfmove_clock,
            self.fullmove_number,
            self.zobrist_hash,
        )
        self.halfmove_clock += 1
        if self.side == BLACK:
            self.fullmove_number += 1
        self.side ^= 1
        self.zobrist_hash ^= ZOBRIST_SIDE_KEY
        return undo

    def pop_null(self, undo: Tuple[int, int, int, int]) -> None:
        (
            self.side,
            self.halfmove_clock,
            self.fullmove_number,
            self.zobrist_hash,
        ) = undo
