from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

from chinese_chess.core import layout as L
from chinese_chess.core.position import Position
from chinese_chess.paths import ENDGAME_EXTENSION_RULES


_PIECES = (
    ("N", L.HORSE, 2),
    ("R", L.ROOK, 2),
    ("C", L.CANNON, 2),
    ("P", L.PAWN, 5),
    ("A", L.ADVISOR, 2),
    ("B", L.ELEPHANT, 2),
)
_SIDE_PATTERN = re.compile(r"(?:[NRCPAB][1-9])+")


@dataclass(frozen=True)
class MaterialDepthRule:
    sides: Tuple[str, str]
    minimum_depth: int
    side_to_move: Optional[str] = None


def _side_signature(position: Position, color: int) -> str:
    base = color * L.PIECES_PER_SIDE
    return "".join(
        "{}{}".format(letter, count)
        for letter, piece_type, _ in _PIECES
        if (count := position.pieces[base + piece_type].bit_count())
    )


def material_key(position: Position) -> Tuple[str, str]:
    sides = (
        _side_signature(position, L.RED),
        _side_signature(position, L.BLACK),
    )
    return tuple(sorted(sides))


def _normalize_side(text: str) -> str:
    if not text or _SIDE_PATTERN.fullmatch(text) is None:
        raise ValueError("invalid material side: {!r}".format(text))
    limits = {letter: limit for letter, _, limit in _PIECES}
    order = {letter: index for index, (letter, _, _) in enumerate(_PIECES)}
    parts = re.findall(r"[NRCPAB][1-9]", text)
    letters = [part[0] for part in parts]
    if len(letters) != len(set(letters)):
        raise ValueError("duplicate material piece in {!r}".format(text))
    parts.sort(key=lambda part: order[part[0]])
    for part in parts:
        if int(part[1]) > limits[part[0]]:
            raise ValueError("too many pieces in {!r}".format(text))
    return "".join(parts)


@lru_cache(maxsize=1)
def rules() -> Tuple[MaterialDepthRule, ...]:
    raw = json.loads(ENDGAME_EXTENSION_RULES.read_text(encoding="utf-8"))
    entries = raw.get("rules")
    if not isinstance(entries, list):
        raise ValueError("extension rules must contain a rules list")
    result = {}
    seen = set()
    for entry in entries:
        sides = entry.get("sides")
        if not isinstance(sides, list) or len(sides) != 2:
            raise ValueError("extension rule must name two sides")
        normalized = tuple(
            sorted((_normalize_side(sides[0]), _normalize_side(sides[1])))
        )
        to_move = entry.get("side_to_move")
        if to_move is not None:
            to_move = _normalize_side(to_move)
            if to_move not in normalized:
                raise ValueError("side to move is not part of the material rule")
        minimum_depth = int(entry.get("minimum_depth", 0))
        if not 1 <= minimum_depth <= 32:
            raise ValueError("minimum depth must be between 1 and 32")
        key = (normalized, to_move)
        if key in seen:
            raise ValueError("duplicate material depth rule for {}".format(key))
        seen.add(key)
        result[key] = MaterialDepthRule(normalized, minimum_depth, to_move)
    return tuple(result.values())


def required_depth_for_material(position: Position) -> int:
    key = material_key(position)
    moving_side = _side_signature(position, position.side)
    for rule in rules():
        if rule.sides != key:
            continue
        if rule.side_to_move is not None and rule.side_to_move != moving_side:
            continue
        return rule.minimum_depth
    return 0
