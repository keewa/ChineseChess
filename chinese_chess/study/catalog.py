from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Tuple

from chinese_chess.paths import STUDIES_DIR

from .game import StudyDataError, StudyGame, parse_study
from .works import StudyWorks, parse_work_order, study_files

CATEGORY_ORDER = (
    "橘中秘·全局",
    "梅花谱·全局",
    "江湖陷阱",
    "基础杀法",
    "杀局解谜",
    "名局赏析",
)
UNCATEGORIZED = "其他"


@dataclass(frozen=True)
class StudyEntry:
    id: str
    title: str
    category: str = UNCATEGORIZED
    work_id: Optional[str] = None
    work_order: Tuple[int, int] = (0, 0)
    group_note: str = ""
    volume_label: str = ""
    path: Optional[Path] = None


def _entry_from_text(
    study_id: str,
    text: str,
    works: StudyWorks,
    category: str = UNCATEGORIZED,
    path: Optional[Path] = None,
) -> Optional[StudyEntry]:
    try:
        raw = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(raw, dict):
        return None
    title = raw.get("title")
    if not isinstance(title, str) or not title.strip():
        return None
    work_id = raw.get("work_id")
    if not isinstance(work_id, str) or not work_id.strip():
        work_id = None
    else:
        work_id = work_id.strip()
    order = parse_work_order(raw.get("work_order"))
    return StudyEntry(
        study_id,
        title.strip(),
        category,
        work_id=work_id,
        work_order=order,
        group_note=works.group_note(category),
        volume_label=works.volume_label(category, order[0]),
        path=path,
    )


def _entry_sort_key(entry: StudyEntry) -> Tuple[int, Tuple[int, int], str, str]:
    try:
        rank = CATEGORY_ORDER.index(entry.category)
    except ValueError:
        rank = len(CATEGORY_ORDER)
    return (rank, entry.work_order, entry.id, entry.category)


class StudyCatalog:
    def __init__(
        self,
        entries: Iterable[StudyEntry],
        loader: Callable[[str], StudyGame],
        works: Optional[StudyWorks] = None,
        directory: Optional[Path] = None,
    ) -> None:
        self.entries: Tuple[StudyEntry, ...] = tuple(entries)
        self._loader = loader
        self.works = works or StudyWorks({}, {})
        self.directory = directory
        self._paths = {
            entry.id: entry.path
            for entry in self.entries
            if entry.path is not None
        }

    def path_of(self, study_id: str) -> Optional[Path]:
        return self._paths.get(study_id)

    def load(self, study_id: str) -> StudyGame:
        if not any(entry.id == study_id for entry in self.entries):
            raise StudyDataError("所选棋局不在局目中")
        return self._loader(study_id)

    def refresh(self) -> "StudyCatalog":
        if self.directory is None:
            return self
        return self.from_directory(self.directory)

    @classmethod
    def bundled(cls) -> "StudyCatalog":
        return cls.from_directory(STUDIES_DIR)

    @classmethod
    def from_directory(cls, directory: Path) -> "StudyCatalog":
        works = StudyWorks.from_directory(directory)
        entries = []
        paths: Dict[str, Path] = {}
        for path in study_files(directory):
            paths[path.stem] = path
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
            relative = path.relative_to(directory)
            category = relative.parts[0] if len(relative.parts) > 1 else UNCATEGORIZED
            entry = _entry_from_text(path.stem, text, works, category=category, path=path)
            if entry is not None:
                entries.append(entry)
        entries.sort(key=_entry_sort_key)

        def load(study_id: str) -> StudyGame:
            path = paths.get(study_id) or directory / (study_id + ".json")
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise StudyDataError("无法读取棋局数据：{}".format(exc)) from exc
            return parse_study(raw, works=works)

        return cls(entries, load, works=works, directory=directory)
