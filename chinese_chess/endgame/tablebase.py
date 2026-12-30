from __future__ import annotations

import struct
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple

from chinese_chess.core import layout as L
from chinese_chess.core.evaluation import evaluate_for_side
from chinese_chess.core.position import Position
from chinese_chess.paths import ENDGAME_DIR

ATTACKER_WIN = "attacker_win"
DRAW = "draw"

TABLE_PATH = ENDGAME_DIR / "single_pawn_vs_single_advisor.wdl"
TABLE_MAGIC = b"XQWDL1\x00\x00"
TABLE_HEADER = struct.Struct("<8sII")

RED_KING_SQUARES = tuple(
    row * 9 + col for row in range(3) for col in range(3, 6)
)
BLACK_KING_SQUARES = tuple(
    row * 9 + col for row in range(7, 10) for col in range(3, 6)
)
ADVISOR_SQUARES = tuple(
    row * 9 + col
    for row, col in ((9, 3), (9, 5), (8, 4), (7, 3), (7, 5))
)
PAWN_SQUARES = tuple(
    [row * 9 + col for row in (3, 4) for col in (0, 2, 4, 6, 8)]
    + [row * 9 + col for row in range(5, 10) for col in range(9)]
)

_RED_KING_INDEX: Dict[int, int] = {
    square: index for index, square in enumerate(RED_KING_SQUARES)
}
_BLACK_KING_INDEX: Dict[int, int] = {
    square: index for index, square in enumerate(BLACK_KING_SQUARES)
}
_ADVISOR_INDEX: Dict[int, int] = {
    square: index + 1 for index, square in enumerate(ADVISOR_SQUARES)
}
_PAWN_INDEX: Dict[int, int] = {
    square: index + 1 for index, square in enumerate(PAWN_SQUARES)
}

STATE_COUNT = (
    len(RED_KING_SQUARES)
    * len(BLACK_KING_SQUARES)
    * (len(ADVISOR_SQUARES) + 1)
    * (len(PAWN_SQUARES) + 1)
    * 2
)
PAYLOAD_BYTES = (STATE_COUNT * 2 + 7) // 8


def encode_state(
    red_king: int,
    black_king: int,
    advisor: Optional[int],
    pawn: Optional[int],
    side: int,
) -> Optional[int]:
    rk = _RED_KING_INDEX.get(red_king)
    bk = _BLACK_KING_INDEX.get(black_king)
    if rk is None or bk is None:
        return None
    ba = 0 if advisor is None else _ADVISOR_INDEX.get(advisor)
    bp = 0 if pawn is None else _PAWN_INDEX.get(pawn)
    if ba is None or bp is None:
        return None
    return ((((rk * 9 + bk) * 6 + ba) * 56 + bp) * 2 + side)


def _first_square(position: Position, piece: int) -> Optional[int]:
    mask = position.pieces[piece]
    if not mask:
        return None
    return (mask & -mask).bit_length() - 1


def _is_attacker_material(position: Position, color: int) -> bool:
    base = color * L.PIECES_PER_SIDE
    if position.pieces[base + L.KING].bit_count() != 1:
        return False
    if position.pieces[base + L.PAWN].bit_count() > 1:
        return False
    return all(
        position.pieces[base + piece_type].bit_count() == 0
        for piece_type in (L.ADVISOR, L.ELEPHANT, L.HORSE, L.ROOK, L.CANNON)
    )


def _is_defender_material(position: Position, color: int) -> bool:
    base = color * L.PIECES_PER_SIDE
    if position.pieces[base + L.KING].bit_count() != 1:
        return False
    if position.pieces[base + L.ADVISOR].bit_count() > 1:
        return False
    return all(
        position.pieces[base + piece_type].bit_count() == 0
        for piece_type in (L.ELEPHANT, L.HORSE, L.ROOK, L.CANNON, L.PAWN)
    )


def _attacker_color(position: Position) -> Optional[int]:
    red_attacker = _is_attacker_material(position, L.RED)
    black_defender = _is_defender_material(position, L.BLACK)
    black_attacker = _is_attacker_material(position, L.BLACK)
    red_defender = _is_defender_material(position, L.RED)
    if red_attacker and black_defender:
        return L.RED
    if black_attacker and red_defender:
        return L.BLACK
    return None


def canonical_index(position: Position) -> Optional[int]:
    attacker = _attacker_color(position)
    if attacker is None:
        return None
    if attacker == L.RED:
        red_king = _first_square(
            position, L.RED * L.PIECES_PER_SIDE + L.KING
        )
        black_king = _first_square(
            position, L.BLACK * L.PIECES_PER_SIDE + L.KING
        )
        advisor = _first_square(
            position, L.BLACK * L.PIECES_PER_SIDE + L.ADVISOR
        )
        pawn = _first_square(position, L.RED * L.PIECES_PER_SIDE + L.PAWN)
        side = 0 if position.side == L.RED else 1
    else:
        red_king_piece = _first_square(
            position, L.RED * L.PIECES_PER_SIDE + L.KING
        )
        black_king_piece = _first_square(
            position, L.BLACK * L.PIECES_PER_SIDE + L.KING
        )
        red_advisor = _first_square(
            position, L.RED * L.PIECES_PER_SIDE + L.ADVISOR
        )
        black_pawn = _first_square(
            position, L.BLACK * L.PIECES_PER_SIDE + L.PAWN
        )

        def flip(square: Optional[int]) -> Optional[int]:
            if square is None:
                return None
            return (9 - square // 9) * 9 + square % 9

        red_king = flip(black_king_piece)
        black_king = flip(red_king_piece)
        advisor = flip(red_advisor)
        pawn = flip(black_pawn)
        side = 0 if position.side == L.BLACK else 1
    assert red_king is not None and black_king is not None
    return encode_state(red_king, black_king, advisor, pawn, side)


@lru_cache(maxsize=1)
def _payload() -> bytes:
    raw = TABLE_PATH.read_bytes()
    if len(raw) < TABLE_HEADER.size:
        raise ValueError("endgame table is too short")
    magic, count, checksum = TABLE_HEADER.unpack_from(raw, 0)
    if magic != TABLE_MAGIC:
        raise ValueError("endgame table has an unknown magic")
    payload = raw[TABLE_HEADER.size :]
    if count != STATE_COUNT or len(payload) != PAYLOAD_BYTES:
        raise ValueError("endgame table has an unexpected shape")
    if zlib.crc32(payload) & 0xFFFFFFFF != checksum:
        raise ValueError("endgame table checksum mismatch")
    return payload


def _value_at(index: int) -> str:
    packed = _payload()[index >> 2]
    value = (packed >> ((index & 3) * 2)) & 3
    return ATTACKER_WIN if value == 1 else DRAW


def probe(position: Position) -> Optional[str]:
    index = canonical_index(position)
    if index is None:
        return None
    return _value_at(index)


def _after(position: Position, move) -> Position:
    child = Position.from_fen(position.fen())
    child.push(move)
    return child


def optimal_root_move(position: Position):
    if probe(position) is None:
        return None
    attacker = _attacker_color(position)
    if attacker is None:
        return None
    moves = position.legal_moves()
    if len(moves) < 2:
        return None
    mover_is_attacker = position.side == attacker
    classified = []
    for move in moves:
        child = _after(position, move)
        child_value = probe(child)
        if child_value is None:
            return None
        if mover_is_attacker:
            quality = 1 if child_value == ATTACKER_WIN else 0
        else:
            quality = 1 if child_value == DRAW else 0
        classified.append((move, quality, child))
    best_quality = max(quality for _, quality, _ in classified)
    candidates = [
        (move, child)
        for move, quality, child in classified
        if quality == best_quality
    ]
    if len(candidates) == len(classified):
        return None
    best_move = None
    best_score = None
    for move, child in candidates:
        score = -evaluate_for_side(child)
        if best_score is None or score > best_score:
            best_move = move
            best_score = score
    return best_move
