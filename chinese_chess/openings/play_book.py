from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

from chinese_chess.core.position import Move


DEFAULT_PLAY_BOOK_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "data"
    / "play_book"
    / "eleeye_book_tree.json"
)

_MOVE_PATTERN = re.compile(r"[a-i][0-9][a-i][0-9]\Z")
_POSITION_PATTERN = re.compile(r"(?:[a-i][0-9][a-i][0-9](?: |\Z))*")
_RandomSource = Union[random.Random, type(random)]


class PlayBookChoice(NamedTuple):
    move: Move
    weight: int
    total_weight: int


class PlayBook:
    """已整理的 ElephantEye 开局树，按完整着法序列查询。"""

    def __init__(self, positions: Dict[str, Tuple[Tuple[str, int], ...]]) -> None:
        self._positions = positions

    @classmethod
    def from_entries(
        cls,
        raw: Mapping[str, Mapping[str, int]],
    ) -> "PlayBook":
        if not isinstance(raw, Mapping) or not raw:
            raise ValueError("开局库必须是非空局面集合")

        positions: Dict[str, Tuple[Tuple[str, int], ...]] = {}
        for prefix, entries in raw.items():
            if not isinstance(prefix, str) or _POSITION_PATTERN.fullmatch(prefix) is None:
                raise ValueError("开局库包含非法着法序列")
            if not isinstance(entries, Mapping) or not entries:
                raise ValueError("开局库局面必须包含后续着法")
            options: List[Tuple[str, int]] = []
            for coordinate, weight in entries.items():
                if (
                    not isinstance(coordinate, str)
                    or _MOVE_PATTERN.fullmatch(coordinate) is None
                ):
                    raise ValueError("开局库包含非法着法")
                if (
                    isinstance(weight, bool)
                    or not isinstance(weight, int)
                    or weight <= 0
                ):
                    raise ValueError("开局库权重必须是正整数")
                options.append((coordinate, weight))
            positions[prefix] = tuple(options)
        return cls(positions)

    @classmethod
    def load(cls, path: Path = DEFAULT_PLAY_BOOK_PATH) -> "PlayBook":
        return cls.from_entries(json.loads(path.read_text(encoding="utf-8")))

    def choose(
        self,
        history: Sequence[str],
        legal_moves: Sequence[Move],
        rng: Optional[_RandomSource] = None,
    ) -> Optional[PlayBookChoice]:
        entries = self._positions.get(" ".join(history))
        if entries is None:
            return None

        legal_by_coordinate = {
            move.coordinate(): move for move in legal_moves
        }
        choices = [
            (legal_by_coordinate[coordinate], weight)
            for coordinate, weight in entries
            if coordinate in legal_by_coordinate
        ]
        if not choices:
            return None

        total_weight = sum(weight for _, weight in choices)
        source = random if rng is None else rng
        ticket = source.randrange(total_weight)
        for move, weight in choices:
            if ticket < weight:
                return PlayBookChoice(move, weight, total_weight)
            ticket -= weight
        raise AssertionError("weighted choice exceeded its total weight")
