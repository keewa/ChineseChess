from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

WORKS_FILENAME = "works.json"


@dataclass(frozen=True)
class WorkInfo:
    id: str
    name: str
    author: Optional[str] = None
    era: Optional[str] = None
    year: Optional[int] = None
    tier: Optional[int] = None
    kind: Optional[str] = None
    catalog: Optional[str] = None
    collation: Optional[str] = None
    volumes: Dict[str, int] = field(default_factory=dict)

    @property
    def group_note(self) -> str:
        parts = []
        if self.author:
            parts.append(self.author)
        date = self.era or ""
        if self.year is not None:
            date = "{}（{}）".format(date, self.year).strip()
        if date:
            parts.append(date)
        return " · ".join(parts)


@dataclass(frozen=True)
class StudyWorks:
    works: Dict[str, WorkInfo]
    category_works: Dict[str, str]

    def get(self, work_id: Optional[str]) -> Optional[WorkInfo]:
        if not work_id:
            return None
        return self.works.get(work_id)

    def group_note(self, category: str) -> str:
        info = self.get(self.category_works.get(category))
        return info.group_note if info else ""

    def volume_label(self, category: str, volume: int) -> str:
        info = self.get(self.category_works.get(category))
        if info is None or volume <= 0:
            return ""
        for name, number in info.volumes.items():
            if number == volume:
                return name
        return ""

    @classmethod
    def from_directory(cls, directory: Path) -> "StudyWorks":
        path = directory / WORKS_FILENAME
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return cls({}, {})
        if not isinstance(raw, dict):
            return cls({}, {})
        works: Dict[str, WorkInfo] = {}
        raw_works = raw.get("works")
        if isinstance(raw_works, dict):
            for work_id, item in raw_works.items():
                if not isinstance(work_id, str) or not isinstance(item, dict):
                    continue
                name = item.get("name")
                if not isinstance(name, str) or not name.strip():
                    continue
                year = item.get("year")
                if isinstance(year, bool) or not isinstance(year, int):
                    year = None
                tier = item.get("tier")
                if isinstance(tier, bool) or not isinstance(tier, int):
                    tier = None
                volumes: Dict[str, int] = {}
                raw_volumes = item.get("volumes")
                if isinstance(raw_volumes, dict):
                    for name_key, number in raw_volumes.items():
                        if (
                            isinstance(name_key, str)
                            and not isinstance(number, bool)
                            and isinstance(number, int)
                            and number > 0
                        ):
                            volumes[name_key] = number
                works[work_id] = WorkInfo(
                    id=work_id,
                    name=name.strip(),
                    author=_text(item.get("author")),
                    era=_text(item.get("era")),
                    year=year,
                    tier=tier,
                    kind=_text(item.get("kind")),
                    catalog=_text(item.get("catalog")),
                    collation=_text(item.get("collation")),
                    volumes=volumes,
                )
        category_works: Dict[str, str] = {}
        raw_groups = raw.get("category_works")
        if isinstance(raw_groups, dict):
            for category, work_id in raw_groups.items():
                if (
                    isinstance(category, str)
                    and isinstance(work_id, str)
                    and work_id in works
                ):
                    category_works[category] = work_id
        return cls(works, category_works)


def _text(value: object) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def study_files(directory: Path) -> List[Path]:
    return sorted(
        item
        for item in directory.rglob("*.json")
        if item.is_file() and item.name != WORKS_FILENAME
    )


def parse_work_order(value: object) -> Tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return (0, 0)
    volume, number = value
    if (
        isinstance(volume, bool)
        or isinstance(number, bool)
        or not isinstance(volume, int)
        or not isinstance(number, int)
    ):
        return (0, 0)
    return (volume, number)
