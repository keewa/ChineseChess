import json
import tempfile
import unittest
from pathlib import Path

from chinese_chess.training.match_report import build_match_report


SETTINGS = {
    "depth": 4,
    "max_plies": 300,
    "nodes_per_move": None,
    "engine_a": {"name": "candidate", "nnue_model": "a.npz", "depth": None},
    "engine_b": {"name": "baseline", "nnue_model": "b.npz", "depth": None},
}


def game(task_id, pair_id, side, winner, reason="no_legal_moves"):
    return {
        "task_id": task_id,
        "pair_id": pair_id,
        "a_side": side,
        "winner": winner,
        "reason": reason,
    }


def write_catalog(path, games, settings=SETTINGS):
    path.write_text(
        json.dumps(
            {
                "format": "chinese-chess-comparison-catalog",
                "version": 1,
                "settings": settings,
                "games": games,
            }
        ),
        encoding="utf-8",
    )


class MatchReportTests(unittest.TestCase):
    def test_combines_batches_and_reports_paired_interval(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.json"
            second = root / "second.json"
            write_catalog(
                first,
                [
                    game(0, "p1", "red", "red"),
                    game(1, "p1", "black", "red"),
                    game(2, "p2", "red", None, "repetition_draw"),
                    game(3, "p2", "black", None, "unresolved"),
                ],
            )
            write_catalog(
                second,
                [
                    game(0, "q1", "red", "red"),
                    game(1, "q1", "black", None, "repetition_draw"),
                ],
            )

            report = build_match_report(
                [first, second],
                seed=7,
                resamples=100,
            )
            repeated = build_match_report(
                [first, second],
                seed=7,
                resamples=100,
            )

        summary = report["summary"]
        self.assertEqual(summary["completed_games"], 6)
        self.assertEqual(summary["A"]["wins"], 2)
        self.assertEqual(summary["A"]["draws"], 2)
        self.assertEqual(summary["A"]["losses"], 1)
        self.assertEqual(summary["A"]["unresolved"], 1)
        self.assertAlmostEqual(summary["A"]["score_rate_excluding_unresolved"], 0.6)
        self.assertEqual(len(report["batches"]), 2)
        interval = report["paired_bootstrap_95ci"]
        self.assertLessEqual(interval["low"], interval["high"])
        self.assertEqual(interval["pairs"], 3)
        self.assertEqual(interval, repeated["paired_bootstrap_95ci"])

    def test_rejects_incompatible_comparison_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.json"
            second = root / "second.json"
            write_catalog(first, [game(0, "p", "red", "red")])
            changed = dict(SETTINGS)
            changed["depth"] = 8
            write_catalog(second, [game(0, "q", "red", "red")], changed)

            with self.assertRaises(ValueError):
                build_match_report([first, second], resamples=10)


if __name__ == "__main__":
    unittest.main()
