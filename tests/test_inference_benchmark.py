import unittest

from chinese_chess.inference_benchmark import measure_inference_cost
from chinese_chess.nnue import ROOK_BUCKET_FEATURE_VERSION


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

    def test_rook_bucket_benchmark_uses_versioned_table(self):
        cost = measure_inference_cost(
            "quiet",
            iterations=500,
            repeats=1,
            warmup_iterations=20,
            feature_version=ROOK_BUCKET_FEATURE_VERSION,
        )

        self.assertEqual(
            cost.feature_version,
            ROOK_BUCKET_FEATURE_VERSION,
        )
        self.assertGreater(cost.nanoseconds_per_node, 0.0)


if __name__ == "__main__":
    unittest.main()
