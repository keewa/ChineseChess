import unittest

from chinese_chess.layout import (
    BLACK,
    RED,
    ROOK,
)
from chinese_chess.nnue import NNUEModel, ROOK_BUCKET_FEATURE_VERSION
from chinese_chess.nnue.diagnostics import diagnose_feature_coverage
from chinese_chess.nnue.features import (
    active_features,
    feature_count_for_version,
)
from chinese_chess.position import Position, START_FEN
from chinese_chess.training_data import TrainingSample


def sample(position, opening, outcome=1, score=100):
    return TrainingSample(
        position,
        outcome,
        score,
        4,
        100,
        0,
        1,
        2,
        opening,
        opening + "-game",
    )


class FeatureDiagnosticTests(unittest.TestCase):
    def test_statistics_use_the_shared_perspective_feature_module(self):
        position = Position.from_fen(START_FEN)
        report = diagnose_feature_coverage(
            [sample(position, "train-opening")],
            [],
        )

        self.assertEqual(
            report["feature_count"],
            feature_count_for_version(report["feature_version"]),
        )
        self.assertEqual(
            report["features_per_perspective"],
            report["feature_count"],
        )
        self.assertEqual(report["feature_layout"], "reachable")
        self.assertEqual(
            report["by_perspective"]["red"]["train_activations"],
            len(active_features(position, RED)),
        )
        self.assertEqual(
            report["by_perspective"]["black"]["train_activations"],
            len(active_features(position, BLACK)),
        )
        self.assertEqual(report["train_frequency"]["maximum"], 2)

    def test_unseen_validation_features_and_loss_cohorts_are_reported(self):
        train_position = Position.from_fen(START_FEN)
        validation_position = Position.from_fen(
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/"
            "P1P1P1P1P/1C2R2C1/9/RNBAKABN1 w - - 0 1"
        )
        report = diagnose_feature_coverage(
            [sample(train_position, "train-opening")],
            [sample(validation_position, "validation-opening")],
            NNUEModel.random(5),
        )

        self.assertGreater(report["validation_unseen_features"], 0)
        self.assertGreater(report["validation_unseen_activations"], 0)
        cohorts = report["validation_loss_by_unseen_feature_share"]
        self.assertEqual(
            sum(item["samples"] for item in cohorts.values()),
            1,
        )
        populated = [
            item for item in cohorts.values() if item["samples"]
        ][0]
        self.assertIsNotNone(populated["total_loss"])
        self.assertIsNotNone(populated["outcome_loss"])
        self.assertTrue(report["model_evaluated"])

    def test_unseen_activations_are_attributed_to_actual_train_families(self):
        train_position = Position.from_fen(START_FEN)
        validation_position = Position.from_fen(
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/"
            "P1P1P1P1P/1C2R2C1/9/RNBAKABN1 w - - 0 1"
        )
        report = diagnose_feature_coverage(
            [sample(train_position, "train-opening")],
            [
                sample(validation_position, "validation-a"),
                sample(validation_position, "validation-b"),
            ],
            opening_families={
                "train-opening": "family-a",
                "validation-a": "family-a",
                "validation-b": "family-b",
            },
        )
        family_report = report["validation_by_family"]

        self.assertEqual(
            family_report["actual_train_families"],
            ["family-a"],
        )
        self.assertTrue(
            family_report["validation_families"]["family-a"][
                "actual_train_family"
            ]
        )
        self.assertFalse(
            family_report["validation_families"]["family-b"][
                "actual_train_family"
            ]
        )
        self.assertEqual(
            family_report[
                "unseen_activations_from_absent_train_families"
            ],
            family_report["validation_families"]["family-b"][
                "unseen_activations"
            ],
        )

    def test_rook_bucket_diagnostics_report_samples_and_coverage(self):
        start = Position.from_fen(START_FEN)
        without_red_rook = list(start.pieces)
        without_red_rook[ROOK] = 0
        validation = Position(without_red_rook, start.side)
        report = diagnose_feature_coverage(
            [sample(start, "train-opening")],
            [sample(validation, "validation-opening")],
            NNUEModel.random(
                59,
                feature_version=ROOK_BUCKET_FEATURE_VERSION,
            ),
        )

        self.assertEqual(report["feature_version"], 6)
        self.assertEqual(report["feature_blocks"], 2)
        self.assertEqual(report["features_per_block"], 692)
        self.assertEqual(report["feature_count"], 1384)
        self.assertEqual(
            report["feature_layout"],
            "reachable_rook_buckets",
        )
        self.assertEqual(
            report["by_perspective"]["red"][
                "train_samples_by_bucket"
            ],
            [0, 1],
        )
        self.assertEqual(
            report["by_perspective"]["red"][
                "validation_samples_by_bucket"
            ],
            [1, 0],
        )
        self.assertEqual(
            report["by_perspective"]["black"][
                "validation_samples_by_bucket"
            ],
            [0, 1],
        )
        self.assertEqual(len(report["train_frequency_by_block"]), 2)
        self.assertEqual(
            len(report["validation_unseen_features_by_block"]),
            2,
        )


if __name__ == "__main__":
    unittest.main()
