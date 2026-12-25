import unittest

from chinese_chess.training.label_audit import audit_label_consistency
from chinese_chess.core.position import Position, START_FEN
from chinese_chess.training.training_data import TrainingSample


def sample(outcome, game_id, opening="opening"):
    return TrainingSample(
        Position.from_fen(START_FEN),
        outcome,
        100,
        4,
        10,
        0,
        1,
        2,
        opening,
        game_id,
    )


class LabelAuditTests(unittest.TestCase):
    def test_same_position_outcomes_are_counted_before_deduplication(self):
        report = audit_label_consistency(
            [
                sample(1, "game-a"),
                sample(1, "game-b"),
                sample(-1, "game-c"),
                sample(1, "game-d")._replace(
                    position=Position.from_fen(
                        START_FEN.replace(" w ", " b ")
                    )
                ),
            ]
        )

        self.assertEqual(report["occurrences"], 4)
        self.assertEqual(report["unique_positions"], 2)
        self.assertEqual(report["repeated_positions"], 1)
        self.assertEqual(report["consistent_repeated_positions"], 0)
        self.assertEqual(report["conflicting_positions"], 1)
        self.assertEqual(report["conflicting_occurrences"], 3)
        self.assertEqual(report["conflicting_occurrence_fraction"], 0.75)
        self.assertAlmostEqual(report["majority_label_agreement"], 2 / 3)
        self.assertEqual(report["duplicate_removed_after_audit"], 2)

    def test_consistent_duplicates_have_full_agreement(self):
        report = audit_label_consistency(
            [
                sample(-1, "game-a"),
                sample(-1, "game-b"),
            ]
        )

        self.assertEqual(report["consistent_repeated_positions"], 1)
        self.assertEqual(report["conflicting_positions"], 0)
        self.assertEqual(report["majority_label_agreement"], 1.0)


if __name__ == "__main__":
    unittest.main()
