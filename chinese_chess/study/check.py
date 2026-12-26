from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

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


def main(argv: Optional[Sequence[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="校验内置或指定的象棋排局")
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="排局文件或目录；省略时检查全部内置排局",
    )
    args = parser.parse_args(argv)
    checks = (
        check_study_paths(args.paths)
        if args.paths
        else check_bundled_studies()
    )
    if not checks:
        print("没有找到可检查的排局文件", file=sys.stderr)
        return 1
    for check in checks:
        if check.passed:
            print("{}：通过（{}）".format(check.source, check.detail))
        else:
            print("{}：未通过：{}".format(check.source, check.detail))
    failed = sum(not check.passed for check in checks)
    print(
        "共 {} 局，{} 局通过，{} 局未通过。".format(
            len(checks),
            len(checks) - failed,
            failed,
        )
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
