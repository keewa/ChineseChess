from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from chinese_chess.ui.play_window import ChessApp


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Chinese chess play interface")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="create a hidden window",
    )
    parser.add_argument(
        "--sound",
        choices=("classic", "wood"),
        default="classic",
        help="sound style: classic chime or wooden click",
    )
    parser.add_argument(
        "--nnue-model",
        type=Path,
        help="local NNUE weight file available from the evaluator switch",
    )
    args = parser.parse_args(argv)
    try:
        ChessApp(
            show_window=not args.headless,
            sound_style=args.sound,
            nnue_model=args.nnue_model,
        ).run()
    except Exception as exc:
        print("gui error: {}".format(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
