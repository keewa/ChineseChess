import unittest

from chinese_chess.inference_benchmark import measure_inference_cost
from chinese_chess.nnue import (
    RELATION_FEATURES_PER_PERSPECTIVE,
    RELATION_WITH_TARGET_FEATURES_PER_PERSPECTIVE,
)


class InferenceBenchmarkTests(unittest.TestCase):
    def test_cost_measurement_includes_spread_and_warmup(self):
        cost = measure_inference_cost(
            "quiet",
            iterations=2000,
            repeats=2,
            warmup_iterations=200,
        )

        self.assertEqual(cost.iterations, 2000)
        self.assertEqual(cost.repeats, 2)
        self.assertGreater(cost.nanoseconds_per_node, 0.0)
        self.assertLessEqual(
            cost.minimum_nanoseconds,
            cost.nanoseconds_per_node,
        )
        self.assertLessEqual(
            cost.nanoseconds_per_node,
            cost.maximum_nanoseconds,
        )

    def test_relation_benchmark_uses_optional_block(self):
        cost = measure_inference_cost(
            "quiet",
            iterations=500,
            repeats=1,
            warmup_iterations=20,
            relation_features=RELATION_FEATURES_PER_PERSPECTIVE,
        )

        self.assertEqual(
            cost.relation_features,
            RELATION_FEATURES_PER_PERSPECTIVE,
        )
        self.assertGreater(cost.nanoseconds_per_node, 0.0)

    def test_target_relation_benchmark_uses_extended_block(self):
        cost = measure_inference_cost(
            "quiet",
            iterations=500,
            repeats=1,
            warmup_iterations=20,
            relation_features=(
                RELATION_WITH_TARGET_FEATURES_PER_PERSPECTIVE
            ),
        )

        self.assertEqual(
            cost.relation_features,
            RELATION_WITH_TARGET_FEATURES_PER_PERSPECTIVE,
        )
        self.assertGreater(cost.nanoseconds_per_node, 0.0)


if __name__ == "__main__":
    unittest.main()
