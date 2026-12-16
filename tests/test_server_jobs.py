import tempfile
import unittest
from pathlib import Path

from chinese_chess.server_jobs import (
    _comparison_summary,
    initialize_comparison,
)


class ServerJobTests(unittest.TestCase):
    def test_comparison_summarizes_both_colors_without_hiding_unresolved(self):
        packets = {
            0: {
                "pair_id": "a",
                "a_side": "red",
                "winner": "red",
                "reason": "no_legal_moves",
            },
            1: {
                "pair_id": "a",
                "a_side": "black",
                "winner": None,
                "reason": "unresolved",
            },
            2: {
                "pair_id": "b",
                "a_side": "red",
                "winner": None,
                "reason": "repetition_draw",
            },
            3: {
                "pair_id": "b",
                "a_side": "black",
                "winner": "red",
                "reason": "no_legal_moves",
            },
        }

        summary = _comparison_summary(packets)

        self.assertEqual(summary["completed_games"], 4)
        self.assertEqual(summary["complete_pairs"], 2)
        self.assertEqual(summary["A"]["wins"], 1)
        self.assertEqual(summary["A"]["losses"], 1)
        self.assertEqual(summary["A"]["draws"], 1)
        self.assertEqual(summary["A"]["unresolved"], 1)
        self.assertEqual(summary["A"]["score_rate_excluding_unresolved"], 0.5)
        self.assertEqual(summary["A"]["score_rate_unresolved_half"], 0.5)

    def test_comparison_job_freezes_two_color_swapped_tasks_per_opening(self):
        with tempfile.TemporaryDirectory() as directory:
            job_dir = Path(directory) / "job"
            job = initialize_comparison(
                job_dir,
                Path("data/openings/wxf_real"),
                "validation",
                "frequency_stratified_v4",
                20261216,
                1,
                20,
                None,
                {"name": "a", "nnue_model": None},
                {"name": "b", "nnue_model": None},
                2,
            )

        openings = len(job["selected_openings"])
        self.assertGreater(openings, 0)
        self.assertEqual(job["total_tasks"], openings * 2)
        self.assertEqual(job["task_kind"], "comparison")
        self.assertEqual(job["engine_a"]["name"], "a")


if __name__ == "__main__":
    unittest.main()
