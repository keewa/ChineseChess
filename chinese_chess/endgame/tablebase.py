from __future__ import annotations

import struct
import zlib
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from chinese_chess.core import layout as L
from chinese_chess.core.evaluation import evaluate_for_side
from chinese_chess.core.position import Position
from chinese_chess.paths import ENDGAME_DIR

ATTACKER_WIN = "attacker_win"
DRAW = "draw"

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

# Single pawn vs single advisor (0~1 advisor, covers captures of the advisor).
TABLE_PATH = ENDGAME_DIR / "single_pawn_vs_single_advisor.wdl"
STATE_COUNT = (
    len(RED_KING_SQUARES)
    * len(BLACK_KING_SQUARES)
    * (len(ADVISOR_SQUARES) + 1)
    * (len(PAWN_SQUARES) + 1)
    * 2
)
PAYLOAD_BYTES = (STATE_COUNT * 2 + 7) // 8

# Single pawn vs two advisors (exactly 2 advisors, captures fall into TABLE_PATH).
TWO_ADVISOR_TABLE_PATH = ENDGAME_DIR / "single_pawn_vs_two_advisors.wdl"
ADVISOR_PAIRS = tuple(combinations(ADVISOR_SQUARES, 2))
_TWO_ADVISOR_INDEX: Dict[Tuple[int, int], int] = {
    tuple(sorted(pair)): index + 1 for index, pair in enumerate(ADVISOR_PAIRS)
}
TWO_ADVISOR_STATE_COUNT = (
    len(RED_KING_SQUARES)
    * len(BLACK_KING_SQUARES)
    * len(ADVISOR_PAIRS)
    * (len(PAWN_SQUARES) + 1)
    * 2
)
TWO_ADVISOR_PAYLOAD_BYTES = (TWO_ADVISOR_STATE_COUNT * 2 + 7) // 8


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
    return ((((rk * 9 + bk) * 6 + ba) * (len(PAWN_SQUARES) + 1) + bp) * 2 + side)


def encode_two_advisor_state(
    red_king: int,
    black_king: int,
    advisors: Tuple[int, int],
    pawn: Optional[int],
    side: int,
) -> Optional[int]:
    rk = _RED_KING_INDEX.get(red_king)
    bk = _BLACK_KING_INDEX.get(black_king)
    ba = _TWO_ADVISOR_INDEX.get(tuple(sorted(advisors)))
    bp = 0 if pawn is None else _PAWN_INDEX.get(pawn)
    if rk is None or bk is None or ba is None or bp is None:
        return None
    pair_count = len(ADVISOR_PAIRS)
    pawn_count = len(PAWN_SQUARES) + 1
    return ((((rk * 9 + bk) * pair_count + (ba - 1)) * pawn_count + bp) * 2 + side)


def _squares(mask: int) -> List[int]:
    out: List[int] = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return out


def _piece_data(position: Position, color: int):
    base = color * L.PIECES_PER_SIDE
    if position.pieces[base + L.KING].bit_count() != 1:
        return None
    for piece_type in (L.ELEPHANT, L.HORSE, L.ROOK, L.CANNON):
        if position.pieces[base + piece_type]:
            return None
    pawns = _squares(position.pieces[base + L.PAWN])
    advisors = _squares(position.pieces[base + L.ADVISOR])
    if len(pawns) > 1:
        return None
    return (
        (position.pieces[base + L.KING] & -position.pieces[base + L.KING]).bit_length() - 1,
        pawns[0] if pawns else None,
        tuple(advisors),
    )


def _canonical(position: Position):
    """Return (attacker, rk, bk, black_advisors, red_pawn, side) in normalized form."""
    red = _piece_data(position, L.RED)
    black = _piece_data(position, L.BLACK)
    if red is None or black is None:
        return None
    rk, rp, ra = red
    bk, bp, ba = black
    if not ra and bp is None and len(ba) in (1, 2):
        return L.RED, rk, bk, ba, rp, (0 if position.side == L.RED else 1)
    if not ba and rp is None and len(ra) in (1, 2):
        def flip(square: Optional[int]) -> Optional[int]:
            if square is None:
                return None
            return (9 - square // 9) * 9 + square % 9

        assert rp is None
        return (
            L.BLACK,
            flip(bk),
            flip(rk),
            tuple(flip(square) for square in ra),
            flip(bp),
            (0 if position.side == L.BLACK else 1),
        )
    return None


def attacker_color(position: Position) -> Optional[int]:
    info = _canonical(position)
    return None if info is None else info[0]


def canonical_index(position: Position) -> Optional[int]:
    info = _canonical(position)
    if info is None or len(info[3]) != 1:
        return None
    _, rk, bk, advisors, pawn, side = info
    return encode_state(rk, bk, advisors[0], pawn, side)


def canonical_two_advisor_index(position: Position) -> Optional[int]:
    info = _canonical(position)
    if info is None or len(info[3]) != 2:
        return None
    _, rk, bk, advisors, pawn, side = info
    return encode_two_advisor_state(rk, bk, advisors, pawn, side)


@lru_cache(maxsize=2)
def _payload(path: Path, count: int, size: int) -> bytes:
    raw = path.read_bytes()
    if len(raw) < TABLE_HEADER.size:
        raise ValueError("endgame table is too short")
    magic, state_count, checksum = TABLE_HEADER.unpack_from(raw, 0)
    if magic != TABLE_MAGIC:
        raise ValueError("endgame table has an unknown magic")
    payload = raw[TABLE_HEADER.size :]
    if state_count != count or len(payload) != size:
        raise ValueError("endgame table has an unexpected shape")
    if zlib.crc32(payload) & 0xFFFFFFFF != checksum:
        raise ValueError("endgame table checksum mismatch")
    return payload


def _value_at(
    index: Optional[int], path: Path, count: int, size: int
) -> Optional[str]:
    assert index is not None
    packed = _payload(path, count, size)[index >> 2]
    value = (packed >> ((index & 3) * 2)) & 3
    return ATTACKER_WIN if value == 1 else DRAW


def probe(position: Position) -> Optional[str]:
    info = _canonical(position)
    if info is None:
        return None
    _, rk, bk, advisors, pawn, side = info
    if len(advisors) == 1:
        return _value_at(
            encode_state(rk, bk, advisors[0], pawn, side),
            TABLE_PATH,
            STATE_COUNT,
            PAYLOAD_BYTES,
        )
    return _value_at(
        encode_two_advisor_state(rk, bk, advisors, pawn, side),
        TWO_ADVISOR_TABLE_PATH,
        TWO_ADVISOR_STATE_COUNT,
        TWO_ADVISOR_PAYLOAD_BYTES,
    )


def _after(position: Position, move) -> Position:
    child = Position.from_fen(position.fen())
    child.push(move)
    return child


def optimal_root_move(position: Position):
    if probe(position) is None:
        return None
    attacker = attacker_color(position)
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
