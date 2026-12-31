import unittest

from chinese_chess.nnue.probes import (
    average_ranks,
    kendall_tau_b,
    ranking_metrics,
    spearman_rank_correlation,
)


class NNUEProbeTests(unittest.TestCase):
    def test_average_ranks_preserves_ties(self):
        ranks = average_ranks([30, 10, 20, 20])
        self.assertEqual(ranks.tolist(), [4.0, 1.0, 2.5, 2.5])

    def test_rank_correlations_detect_order_and_reverse(self):
        reference = [1, 2, 2, 4, 7]
        prediction = [2, 4, 4, 8, 14]
        self.assertAlmostEqual(
            spearman_rank_correlation(reference, prediction),
            1.0,
        )
        self.assertAlmostEqual(
            kendall_tau_b(reference, prediction),
            1.0,
        )
        unique = [1, 2, 3, 4, 5]
        self.assertAlmostEqual(
            spearman_rank_correlation(
                unique,
                list(reversed(unique)),
            ),
            -1.0,
        )
        self.assertAlmostEqual(
            kendall_tau_b(unique, list(reversed(unique))),
            -1.0,
        )

    def test_ranking_metrics_report_signed_agreement(self):
        metrics = ranking_metrics(
            [-200, -100, 0, 100, 200],
            [-220, -80, 0, 90, 210],
        )
        self.assertEqual(metrics.samples, 5)
        self.assertAlmostEqual(metrics.spearman, 1.0)
        self.assertAlmostEqual(metrics.sign_agreement, 1.0)
        self.assertEqual(metrics.mean_error_cp, 0.0)
        self.assertEqual(metrics.mae_cp, 12.0)


if __name__ == "__main__":
    unittest.main()
