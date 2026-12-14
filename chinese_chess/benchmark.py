from __future__ import annotations

import argparse
import time
from typing import NamedTuple, Optional, Sequence

from .position import Position, START_FEN
from .search import SearchResult, search


class BenchmarkCase(NamedTuple):
    name: str
    fen: str
    depth: int


BENCHMARK_CASES = (
    BenchmarkCase("opening", START_FEN, 3),
    BenchmarkCase(
        "middlegame",
        "CRH1k1e2/3ca4/4ea3/9/2hr5/9/9/4E4/4A4/4KA3 w - - 0 1",
        4,
    ),
    BenchmarkCase(
        "tactical",
        "5a3/3k5/3aR4/9/5r3/5h3/9/3A1A3/5K3/2EC2E2 w - - 0 1",
        3,
    ),
)


def run_case(case: BenchmarkCase) -> SearchResult:
    return search(Position.from_fen(case.fen), case.depth)


def _variation_text(result: SearchResult) -> str:
    return " ".join(move.coordinate() for move in result.principal_variation)


def _print_case(case: BenchmarkCase, result: SearchResult) -> None:
    print("case {} depth {}".format(case.name, result.depth))
    for info in result.iterations:
        variation = " ".join(move.coordinate() for move in info.principal_variation)
        print(
            "  depth {} nodes {} score {} pv {}".format(
                info.depth,
                info.nodes,
                info.score,
                variation,
            )
        )
    print(
        "  total nodes {} score {} pv {}".format(
            result.nodes,
            result.score,
            _variation_text(result),
        )
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chinese chess search benchmark")
    parser.add_argument(
        "--case",
        choices=[case.name for case in BENCHMARK_CASES],
        help="run only one named case",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    cases = [
        case for case in BENCHMARK_CASES if args.case is None or case.name == args.case
    ]
    for case in cases:
        started = time.perf_counter()
        result = run_case(case)
        elapsed = time.perf_counter() - started
        _print_case(case, result)
        print("  time {:.3f} s".format(elapsed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
