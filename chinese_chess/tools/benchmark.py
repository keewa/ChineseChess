from __future__ import annotations

import argparse
import math
import platform
import statistics
import time
from typing import List, NamedTuple, Optional, Sequence

from chinese_chess.core.position import Position, START_FEN
from ..search import SearchResult, search


TIME_LIMIT_MAX_DEPTH = 64


class BenchmarkCase(NamedTuple):
    name: str
    fen: str
    depth: int


class BenchmarkRun(NamedTuple):
    result: SearchResult
    elapsed: float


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


def measure_case(
    case: BenchmarkCase,
    time_limit: Optional[float] = None,
    backend: Optional[str] = None,
) -> BenchmarkRun:
    position = Position.from_fen(case.fen)
    started = time.perf_counter()
    if time_limit is None:
        result = search(position, case.depth, backend=backend)
    else:
        result = search(
            position,
            TIME_LIMIT_MAX_DEPTH,
            deadline=started + time_limit,
            backend=backend,
        )
    return BenchmarkRun(result, time.perf_counter() - started)


def run_case(case: BenchmarkCase) -> SearchResult:
    return measure_case(case).result


def _variation_text(result: SearchResult) -> str:
    return " ".join(move.coordinate() for move in result.principal_variation)


def _print_case_header(
    case: BenchmarkCase,
    time_limit: Optional[float],
) -> None:
    if time_limit is None:
        print("case {} depth {}".format(case.name, case.depth))
    else:
        print("case {} limit {:.3f} s".format(case.name, time_limit))


def _print_iterations(result: SearchResult) -> None:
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


def _print_run(run: BenchmarkRun, index: Optional[int] = None) -> None:
    result = run.result
    nodes_per_second = result.nodes / run.elapsed if run.elapsed else 0.0
    prefix = "  " if index is None else "  run {} ".format(index)
    print(
        "{}total depth {} nodes {} score {} time {:.3f} s nps {:.0f} pv {}".format(
            prefix,
            result.depth,
            result.nodes,
            result.score,
            run.elapsed,
            nodes_per_second,
            _variation_text(result),
        )
    )


def _print_summary(runs: Sequence[BenchmarkRun]) -> None:
    elapsed_values = [run.elapsed for run in runs]
    node_values = [run.result.nodes for run in runs]
    nps_values = [
        run.result.nodes / run.elapsed if run.elapsed else 0.0 for run in runs
    ]
    depths = ", ".join(sorted({str(run.result.depth) for run in runs}))
    scores = ", ".join(sorted({str(run.result.score) for run in runs}))
    print(
        (
            "  summary runs {} depths {} nodes median {} scores {} "
            "time median {:.3f} s range {:.3f}-{:.3f} s nps median {:.0f}"
        ).format(
            len(runs),
            depths,
            statistics.median(node_values),
            scores,
            statistics.median(elapsed_values),
            min(elapsed_values),
            max(elapsed_values),
            statistics.median(nps_values),
        )
    )


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chinese chess search benchmark")
    parser.add_argument(
        "--case",
        choices=[case.name for case in BENCHMARK_CASES],
        help="run only one named case",
    )
    parser.add_argument(
        "--seconds",
        type=_positive_float,
        help="limit each search to this many seconds instead of a fixed depth",
    )
    parser.add_argument(
        "--repeat",
        type=_positive_int,
        default=1,
        help="run each case this many times",
    )
    parser.add_argument(
        "--warmup",
        type=_nonnegative_int,
        default=0,
        help="run each case this many times before measuring",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "python", "native"),
        default=None,
        help="search implementation",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    cases = [
        case for case in BENCHMARK_CASES if args.case is None or case.name == args.case
    ]
    print(
        "interpreter {} {}".format(
            platform.python_implementation(),
            platform.python_version(),
        )
    )
    for case in cases:
        for _ in range(args.warmup):
            measure_case(case, args.seconds, args.backend)
        runs: List[BenchmarkRun] = [
            measure_case(case, args.seconds, args.backend)
            for _ in range(args.repeat)
        ]
        _print_case_header(case, args.seconds)
        if len(runs) == 1:
            _print_iterations(runs[0].result)
            _print_run(runs[0])
        else:
            for index, run in enumerate(runs, 1):
                _print_run(run, index)
            _print_summary(runs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
