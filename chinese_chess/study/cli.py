from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--check" in arguments:
        arguments.remove("--check")
        from .check import main as check_main

        return check_main(arguments)
    parser = argparse.ArgumentParser(description="Xiangqi endgame study viewer")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="create a hidden window",
    )
    args = parser.parse_args(arguments)
    from chinese_chess.ui.study_window import StudyApp

    try:
        StudyApp(show_window=not args.headless).run()
    except Exception as exc:
        print("study error: {}".format(exc), file=sys.stderr)
        return 1
    return 0
