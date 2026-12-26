from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Iterable, List

from .game import parse_study


@dataclass(frozen=True)
class StudyCheck:
    source: str
    passed: bool
    detail: str


def _check_source(source: str, read_text) -> StudyCheck:
    try:
        game = parse_study(json.loads(read_text()))
    except Exception as exc:
        detail = str(exc) or type(exc).__name__
        return StudyCheck(source, False, detail)
    return StudyCheck(source, True, game.title)


def check_study_path(path: Path) -> StudyCheck:
    return _check_source(
        str(path),
        lambda: path.read_text(encoding="utf-8"),
    )


def _files_from_paths(paths: Iterable[Path]) -> List[Path]:
    files: List[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(
                sorted(item for item in path.glob("*.json") if item.is_file())
            )
        else:
            files.append(path)
    return files


def check_study_paths(paths: Iterable[Path]) -> List[StudyCheck]:
    return [check_study_path(path) for path in _files_from_paths(paths)]


def check_bundled_studies() -> List[StudyCheck]:
    data = resources.files("chinese_chess.study").joinpath("data")
    files = sorted(
        (item for item in data.iterdir() if item.name.endswith(".json")),
        key=lambda item: item.name,
    )
    return [
        _check_source(
            item.name,
            lambda item=item: item.read_text(encoding="utf-8"),
        )
        for item in files
    ]
