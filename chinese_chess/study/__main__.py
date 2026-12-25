from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from chinese_chess.ui.study_window import StudyApp


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Xiangqi endgame study viewer")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="create a hidden window",
    )
    args = parser.parse_args(argv)
    try:
        StudyApp(show_window=not args.headless).run()
    except Exception as exc:
        print("study error: {}".format(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
