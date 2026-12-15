import tempfile
import unittest
from pathlib import Path

from chinese_chess.openings import Opening
from chinese_chess.selfplay import (
    BUILTIN_OPENINGS,
    EngineConfig,
    _build_parser,
    build_game_schedule,
    partition_openings,
    play_games_parallel,
)
from chinese_chess.training_data import read_training_data


def deterministic_result(record):
    return (
        record.moves,
        record.winner,
        record.reason,
        record.formal_data_eligible,
        tuple(
            (
                move.side,
                move.coordinate,
                move.depth,
                move.score,
                move.nodes,
                move.engine,
            )
            for move in record.move_records
        ),
    )


class ParallelSelfPlayTests(unittest.TestCase):
    def test_parallel_results_and_training_data_match_serial(self):
        serial = play_games_parallel(
            4,
            1,
            max_plies=20,
            workers=1,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.bin"
            parallel = play_games_parallel(
                4,
                1,
                max_plies=20,
                workers=2,
                training_output=path,
            )
            dataset = read_training_data(path)

            self.assertEqual(
                tuple(map(deterministic_result, parallel)),
                tuple(map(deterministic_result, serial)),
            )
            self.assertEqual(dataset.metadata["games"], 4)
            self.assertEqual(
                dataset.metadata["samples"],
                len(dataset.samples),
            )
            self.assertEqual(
                list(Path(directory).glob(".training.bin.*")),
                [],
            )

    def test_parser_accepts_parallel_workers(self):
        args = _build_parser().parse_args(["--workers", "3"])
        self.assertEqual(args.workers, 3)

    def test_parallel_mode_rejects_external_engine_processes(self):
        external = EngineConfig("external", ("python", "-m", "engine"))
        with self.assertRaisesRegex(ValueError, "built-in"):
            play_games_parallel(
                1,
                1,
                red_config=external,
                workers=2,
            )

    def test_training_schedule_does_not_create_swapped_games(self):
        schedule = build_game_schedule(
            4,
            BUILTIN_OPENINGS,
            paired=False,
        )

        self.assertEqual(len(schedule), 4)
        self.assertEqual(
            {scheduled.setup.variant for scheduled in schedule},
            {"standard"},
        )
        self.assertEqual(
            {scheduled.setup.opening for scheduled in schedule},
            {opening.name for opening in BUILTIN_OPENINGS},
        )

    def test_opening_partition_is_deterministic_and_covers_all_groups(self):
        openings = [
            Opening(
                "opening_{:03d}".format(index),
                ("h2e2",),
                "start",
                "synthetic",
                "",
                "test",
            )
            for index in range(100)
        ]

        first = partition_openings(openings)
        second = partition_openings(openings)

        self.assertEqual(first, second)
        self.assertEqual(
            set(first.values()),
            {"train", "validation", "test"},
        )
        self.assertEqual(len(first), 100)


if __name__ == "__main__":
    unittest.main()
