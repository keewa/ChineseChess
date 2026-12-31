from __future__ import annotations

import zlib
from functools import lru_cache
from typing import Dict, Optional, Tuple

from chinese_chess.core import layout as L
from chinese_chess.core.position import Position
from chinese_chess.paths import ENDGAME_DIR


CARD_PATH = ENDGAME_DIR / "strategy_cards.xqsc"
_MAGIC = b"XQSC1\x00\x00\x00"
_PIECE_SWAP = str.maketrans(
    "rnbakcpRNBAKCP",
    "RNBAKCP" + "rnbakcp",
)

CardKey = Tuple[str, int]
CardMove = Tuple[int, int]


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
def cards() -> Dict[CardKey, CardMove]:
    raw = CARD_PATH.read_bytes()
    if not raw.startswith(_MAGIC):
        raise ValueError("strategy card file has an unknown format")
    try:
        text = zlib.decompress(raw[len(_MAGIC) :]).decode("utf-8")
    except (zlib.error, UnicodeDecodeError) as exc:
        raise ValueError("strategy card file is damaged") from exc
    result: Dict[CardKey, CardMove] = {}
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line:
            continue
        try:
            board, side_text, source_text, target_text = line.split("|")
            key = (board, int(side_text))
            move = (int(source_text), int(target_text))
        except (ValueError, TypeError) as exc:
            raise ValueError(
                "invalid strategy card at line {}".format(line_number)
            ) from exc
        previous = result.get(key)
        if previous is not None and previous != move:
            raise ValueError("strategy cards disagree at line {}".format(line_number))
        result[key] = move
    return result


def has_card(position: Position) -> bool:
    normal, mirrored = _position_keys(position)
    table = cards()
    return normal in table or mirrored in table


def card_move(position: Position):
    normal, mirrored = _position_keys(position)
    table = cards()
    if normal in table:
        source, target = table[normal]
    elif mirrored in table:
        canonical_source, canonical_target = table[mirrored]

        def flip(square: int) -> int:
            return (9 - square // 9) * 9 + square % 9

        source = flip(canonical_source)
        target = flip(canonical_target)
    else:
        return None
    for move in position.legal_moves():
        if move.from_square == source and move.to_square == target:
            return move
    raise ValueError("strategy card contains an illegal move for its position")
