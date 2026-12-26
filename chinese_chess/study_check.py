from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from chinese_chess.study.check import check_bundled_studies, check_study_paths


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
