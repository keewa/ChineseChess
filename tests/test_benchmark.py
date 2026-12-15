import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from chinese_chess.benchmark import (
    BENCHMARK_CASES,
    TIME_LIMIT_MAX_DEPTH,
    BenchmarkRun,
    _build_parser,
    main,
    measure_case,
)
from chinese_chess.search import SearchResult


class BenchmarkTests(unittest.TestCase):
    def test_time_limit_searches_with_a_deadline(self):
        result = SearchResult(None, 0, 0, 0, (), ())
        case = BENCHMARK_CASES[0]

        with (
            patch("chinese_chess.benchmark.search", return_value=result) as search,
            patch(
                "chinese_chess.benchmark.time.perf_counter",
                side_effect=(10.0, 10.25),
            ),
        ):
            run = measure_case(case, 0.5)

        self.assertIs(run.result, result)
        self.assertEqual(run.elapsed, 0.25)
        args, kwargs = search.call_args
        self.assertEqual(args[1], TIME_LIMIT_MAX_DEPTH)
        self.assertEqual(kwargs["deadline"], 10.5)

    def test_parser_accepts_repeated_time_limited_runs(self):
        args = _build_parser().parse_args(
            [
                "--case",
                "tactical",
                "--seconds",
                "0.25",
                "--repeat",
                "3",
                "--warmup",
                "2",
            ]
        )

        self.assertEqual(args.case, "tactical")
        self.assertEqual(args.seconds, 0.25)
        self.assertEqual(args.repeat, 3)
        self.assertEqual(args.warmup, 2)

    def test_parser_rejects_invalid_measurement_settings(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                _build_parser().parse_args(["--seconds", "nan"])
            with self.assertRaises(SystemExit):
                _build_parser().parse_args(["--repeat", "0"])
            with self.assertRaises(SystemExit):
                _build_parser().parse_args(["--warmup", "-1"])

    def test_repeated_runs_print_a_comparison_summary(self):
        result = SearchResult(None, 0, 1, 100, (), ())
        runs = [
            BenchmarkRun(result, 0.10),
            BenchmarkRun(result, 0.20),
        ]
        output = io.StringIO()

        with (
            patch("chinese_chess.benchmark.measure_case", side_effect=runs),
            redirect_stdout(output),
        ):
            exit_code = main(["--case", "tactical", "--repeat", "2"])

        self.assertEqual(exit_code, 0)
        self.assertIn("summary runs 2", output.getvalue())
        self.assertIn("nodes median 100", output.getvalue())
        self.assertIn("time median 0.150 s range 0.100-0.200 s", output.getvalue())

    def test_warmup_runs_are_not_part_of_the_summary(self):
        result = SearchResult(None, 0, 1, 100, (), ())
        runs = [
            BenchmarkRun(result, 0.30),
            BenchmarkRun(result, 0.10),
            BenchmarkRun(result, 0.20),
        ]
        output = io.StringIO()

        with (
            patch("chinese_chess.benchmark.measure_case", side_effect=runs),
            redirect_stdout(output),
        ):
            main(["--case", "tactical", "--warmup", "1", "--repeat", "2"])

        self.assertIn("summary runs 2", output.getvalue())
        self.assertIn("time median 0.150 s range 0.100-0.200 s", output.getvalue())


if __name__ == "__main__":
    unittest.main()
