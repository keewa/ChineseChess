import tempfile
import unittest
from pathlib import Path

from chinese_chess.nnue import NNUEModel, save_model
from chinese_chess.openings import Opening
from chinese_chess.rules import NO_LEGAL_MOVES, RULESET_SIMPLIFIED
from chinese_chess.selfplay import (
    BUILTIN_OPENINGS,
    EngineConfig,
    GameRecord,
    MoveRecord,
    _build_parser,
    balanced_opening_order,
    build_game_schedule,
    plan_opening_splits,
    partition_openings,
    play_games_parallel,
    training_coverage,
    validate_training_coverage,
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
    def test_coverage_counts_only_formal_games_and_unique_positions(self):
        record = GameRecord(
            ("a1a2",),
            0,
            NO_LEGAL_MOVES,
            RULESET_SIMPLIFIED,
            True,
            opening="mate-opening",
            opening_family="test-family",
            start_fen="9/9/9/9/9/9/9/9/R8/K2k5 w - - 0 1",
            move_records=(
                MoveRecord(0, "a1a2", 4, 500_000, 10, 0, "builtin"),
            ),
        )
        excluded = GameRecord(
            (),
            None,
            "natural_limit_draw",
            RULESET_SIMPLIFIED,
            False,
            touched_simplified_rule=True,
            opening="draw-opening",
            opening_family="empty-family",
        )

        coverage = training_coverage((record, excluded))
        self.assertEqual(
            coverage["valid_games_by_family"],
            {"test-family": 1},
        )
        self.assertEqual(
            coverage["unique_positions_by_family"],
            {"test-family": 1},
        )
        validate_training_coverage(
            coverage,
            ("test-family",),
            1,
            1,
        )
        with self.assertRaisesRegex(ValueError, "empty-family"):
            validate_training_coverage(
                coverage,
                ("test-family", "empty-family"),
                1,
                1,
            )

    def test_failed_coverage_gate_does_not_write_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "dataset.bin"
            with self.assertRaisesRegex(
                ValueError,
                "coverage requirements not met",
            ):
                play_games_parallel(
                    1,
                    1,
                    max_plies=2,
                    openings=(BUILTIN_OPENINGS[0],),
                    training_output=output,
                    paired_schedule=False,
                    opening_splits={
                        BUILTIN_OPENINGS[0].name: "train",
                    },
                    required_coverage_families=("unclassified",),
                    min_valid_games_per_family=1,
                    min_unique_positions_per_family=1,
                )

            self.assertFalse(output.exists())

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
            manifest_path = Path(str(path) + ".manifest.json")

            self.assertEqual(
                tuple(map(deterministic_result, parallel)),
                tuple(map(deterministic_result, serial)),
            )
            self.assertEqual(dataset.metadata["games"], 4)
            self.assertEqual(
                dataset.metadata["samples"],
                len(dataset.samples),
            )
            self.assertTrue(manifest_path.exists())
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
            {"train", "validation", "development"},
        )
        self.assertEqual(len(first), 100)

    def test_family_holdout_and_balanced_coverage_are_explicit(self):
        families = (
            "central",
            "immortal",
            "flying",
            "horse",
            "advisor",
        )
        openings = [
            Opening(
                "{}_{:02d}".format(family, index),
                ("h2e2",),
                "start",
                "test_source",
                "",
                family,
            )
            for family in families
            for index in range(10)
        ]

        plan = plan_opening_splits(openings, seed=17)
        held_out = plan.metadata["held_out_family"]
        self.assertIn(held_out, families)
        self.assertTrue(plan.metadata["has_holdout"])
        for opening in openings:
            split = plan.assignments[opening.name]
            if opening.family == held_out:
                self.assertEqual(split, "heldout")
            else:
                self.assertIn(
                    split,
                    {"train", "validation", "development"},
                )
        for family in families:
            counts = plan.metadata["families"][family]
            if family != held_out:
                self.assertGreater(counts["train"], 0)
                self.assertGreater(counts["validation"], 0)

        ordered = balanced_opening_order(openings, seed=17)
        self.assertEqual(
            {opening.family for opening in ordered[: len(families)]},
            set(families),
        )

    def test_representative_split_keeps_family_frequency_in_every_partition(self):
        family_sizes = {
            "central": 100,
            "immortal": 20,
            "horse": 10,
        }
        openings = [
            Opening(
                "{}_{:03d}".format(family, index),
                ("h2e2",),
                "start",
                "test_source",
                "",
                family,
            )
            for family, size in family_sizes.items()
            for index in range(size)
        ]

        plan = plan_opening_splits(
            openings,
            seed=17,
            policy="frequency_stratified_v4",
        )

        self.assertEqual(
            plan.metadata["version"],
            "frequency_stratified_v4",
        )
        self.assertIsNone(plan.metadata["held_out_family"])
        self.assertEqual(
            plan.metadata["heldout_scope"],
            "representative_openings",
        )
        self.assertTrue(plan.metadata["has_holdout"])
        self.assertEqual(
            set(plan.assignments),
            {opening.name for opening in openings},
        )
        for family in family_sizes:
            counts = plan.metadata["families"][family]
            self.assertGreater(counts["train"], 0)
            self.assertGreater(counts["validation"], 0)
            self.assertGreater(counts["development"], 0)
            self.assertGreater(counts["heldout"], 0)
            self.assertEqual(
                counts["train"],
                max(
                    counts[key]
                    for key in (
                        "train",
                        "validation",
                        "development",
                        "heldout",
                    )
                ),
            )
            self.assertEqual(
                sum(
                    counts[key]
                    for key in (
                        "train",
                        "validation",
                        "development",
                        "heldout",
                    )
                ),
                counts["total"],
            )

    def test_nnue_and_baseline_engines_can_be_swapped_in_parallel(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.npz"
            save_model(model_path, NNUEModel.random(3))
            baseline = EngineConfig("baseline")
            nnue = EngineConfig("nnue-test", None, str(model_path))

            records = play_games_parallel(
                2,
                1,
                max_plies=4,
                red_config=baseline,
                black_config=nnue,
                workers=2,
            )

            self.assertEqual(len(records), 2)
            self.assertEqual(
                (
                    records[0].red_engine,
                    records[0].black_engine,
                ),
                ("baseline", "nnue-test"),
            )
            self.assertEqual(
                (
                    records[1].red_engine,
                    records[1].black_engine,
                ),
                ("nnue-test", "baseline"),
            )


if __name__ == "__main__":
    unittest.main()
