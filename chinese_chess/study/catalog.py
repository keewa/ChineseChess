from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Tuple

from chinese_chess.paths import STUDIES_DIR

from .game import StudyDataError, StudyGame, parse_study

CATEGORY_ORDER = ("江湖陷阱", "古谱妙手", "基础杀法", "杀局解谜", "名局赏析")
UNCATEGORIZED = "其他"


@dataclass(frozen=True)
class StudyEntry:
    id: str
    title: str
    category: str = UNCATEGORIZED


def _entry_from_text(study_id: str, text: str) -> Optional[StudyEntry]:
    try:
        raw = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(raw, dict):
        return None
    title = raw.get("title")
    if not isinstance(title, str) or not title.strip():
        return None
    category = raw.get("category")
    if not isinstance(category, str) or not category.strip():
        category = UNCATEGORIZED
    return StudyEntry(study_id, title.strip(), category.strip())


def _entry_sort_key(entry: StudyEntry) -> Tuple[int, str, str]:
    try:
        rank = CATEGORY_ORDER.index(entry.category)
    except ValueError:
        rank = len(CATEGORY_ORDER)
    return (rank, entry.category, entry.id)


class StudyCatalog:
    def __init__(
        self,
        entries: Iterable[StudyEntry],
        loader: Callable[[str], StudyGame],
    ) -> None:
        self.entries: Tuple[StudyEntry, ...] = tuple(entries)
        self._loader = loader

    def load(self, study_id: str) -> StudyGame:
        if not any(entry.id == study_id for entry in self.entries):
            raise StudyDataError("所选棋局不在局目中")
        return self._loader(study_id)

    @classmethod
    def bundled(cls) -> "StudyCatalog":
        return cls.from_directory(STUDIES_DIR)

    @classmethod
    def from_directory(cls, directory: Path) -> "StudyCatalog":
        entries = []
        for path in sorted(directory.glob("*.json")):
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
            entry = _entry_from_text(path.stem, text)
            if entry is not None:
                entries.append(entry)
        entries.sort(key=_entry_sort_key)

        def load(study_id: str) -> StudyGame:
            path = directory / (study_id + ".json")
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise StudyDataError("无法读取棋局数据：{}".format(exc)) from exc
            return parse_study(raw)

        return cls(entries, load)
