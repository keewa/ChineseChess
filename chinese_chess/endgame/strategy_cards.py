from __future__ import annotations

import zlib
from functools import lru_cache
from typing import Dict, NamedTuple, Optional, Tuple

from chinese_chess.core import layout as L
from chinese_chess.core.position import (
    Position,
    ZOBRIST_PIECE_KEYS,
    ZOBRIST_SIDE_KEY,
)
from chinese_chess.paths import ENDGAME_DIR


CARD_PATH = ENDGAME_DIR / "strategy_cards.xqsc"
_MAGIC = b"XQSC2\x00\x00\x00"
_PIECE_SWAP = str.maketrans(
    "rnbakcpRNBAKCP",
    "RNBAKCP" + "rnbakcp",
)

CardKey = Tuple[str, int]
CardMove = Tuple[int, int]
CardResult = int

LOSS = -1
DRAW = 0
WIN = 1


class Card(NamedTuple):
    move: CardMove
    result: CardResult


def _mirror_board(board: str) -> str:
    return "/".join(
        row.translate(_PIECE_SWAP) for row in reversed(board.split("/"))
    )


def _position_keys(position: Position):
    fields = position.fen().split()
    board = fields[0]
    side = 0 if position.side == L.RED else 1
    return (board, side), (_mirror_board(board), 1 - side)


@lru_cache(maxsize=1)
def cards() -> Dict[CardKey, Card]:
    raw = CARD_PATH.read_bytes()
    return decode_cards(raw)


def decode_cards(raw: bytes) -> Dict[CardKey, Card]:
    if not raw.startswith(_MAGIC):
        raise ValueError("strategy card file has an unknown format")
    try:
        text = zlib.decompress(raw[len(_MAGIC) :]).decode("utf-8")
    except (zlib.error, UnicodeDecodeError) as exc:
        raise ValueError("strategy card file is damaged") from exc
    result: Dict[CardKey, Card] = {}
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line:
            continue
        try:
            (
                board,
                side_text,
                source_text,
                target_text,
                result_text,
            ) = line.split("|")
            key = (board, int(side_text))
            move = (int(source_text), int(target_text))
            card_result = int(result_text)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                "invalid strategy card at line {}".format(line_number)
            ) from exc
        if key[1] not in (0, 1):
            raise ValueError(
                "invalid strategy card side at line {}".format(line_number)
            )
        if card_result not in (LOSS, DRAW, WIN):
            raise ValueError(
                "invalid strategy card result at line {}".format(line_number)
            )
        card = Card(move, card_result)
        previous = result.get(key)
        if previous is not None and previous != card:
            raise ValueError("strategy cards disagree at line {}".format(line_number))
        result[key] = card
    return result


def has_card(position: Position) -> bool:
    normal, mirrored = _position_keys(position)
    table = cards()
    return normal in table or mirrored in table


def card(position: Position):
    normal, mirrored = _position_keys(position)
    table = cards()
    if normal in table:
        entry = table[normal]
        source, target = entry.move
        result = entry.result
    elif mirrored in table:
        entry = table[mirrored]
        canonical_source, canonical_target = entry.move
        result = entry.result

        def flip(square: int) -> int:
            return (9 - square // 9) * 9 + square % 9

        source = flip(canonical_source)
        target = flip(canonical_target)
    else:
        return None
    for move in position.legal_moves():
        if move.from_square == source and move.to_square == target:
            return move, result
    raise ValueError("strategy card contains an illegal move for its position")


def card_move(position: Position):
    entry = card(position)
    return None if entry is None else entry[0]


def _native_board_hash(board: str, side: int) -> Tuple[int, int, int]:
    hash_value = ZOBRIST_SIDE_KEY if side else 0
    piece_count = 0
    major_count = 0
    for fen_row, row_text in enumerate(board.split("/")):
        row = L.BOARD_HEIGHT - 1 - fen_row
        column = 0
        for character in row_text:
            if character.isdigit():
                column += int(character)
            else:
                piece = L.CHAR_TO_PIECE[character]
                hash_value ^= ZOBRIST_PIECE_KEYS[piece][
                    row * L.BOARD_WIDTH + column
                ]
                piece_count += 1
                if piece % L.PIECES_PER_SIDE in (L.HORSE, L.ROOK, L.CANNON):
                    major_count += 1
                column += 1
    return hash_value, piece_count, major_count


@lru_cache(maxsize=1)
def _native_table_data():
    table = cards()
    entries: Dict[int, Tuple[int, int, int]] = {}
    max_pieces = 0
    max_major = 0
    for (board, side), entry in table.items():
        source, target = entry.move
        for target_board, target_side, source_square, target_square in (
            (board, side, source, target),
            (
                _mirror_board(board),
                1 - side,
                (9 - source // 9) * 9 + source % 9,
                (9 - target // 9) * 9 + target % 9,
            ),
        ):
            key, pieces, major = _native_board_hash(
                target_board,
                target_side,
            )
            max_pieces = max(max_pieces, pieces)
            max_major = max(max_major, major)
            value = (source_square, target_square, entry.result)
            previous = entries.get(key)
            if previous is not None and previous != value:
                raise ValueError("strategy card position hash collision")
            entries[key] = value
    ordered = tuple(
        (key, value[0], value[1], value[2])
        for key, value in sorted(entries.items())
    )
    return ordered, max_pieces, max_major


def native_entries():
    return _native_table_data()[0]


def native_max_pieces() -> int:
    return _native_table_data()[1]


def native_max_major() -> int:
    return _native_table_data()[2]
