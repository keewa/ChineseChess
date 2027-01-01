import json
import tempfile
import unittest
from pathlib import Path

from chinese_chess.training.resumable_selfplay import JOB_FORMAT, JOB_VERSION
from chinese_chess.training.scheduler import (
    WorkerDemand,
    apply_schedule,
    plan_worker_allocation,
    schedule_manifest,
)


def job_directory(root, name, total):
    path = root / name
    path.mkdir()
    (path / "job.json").write_text(
        json.dumps(
            {
                "format": JOB_FORMAT,
                "version": JOB_VERSION,
                "task_kind": "comparison",
                "total_tasks": total,
            }
        ),
        encoding="utf-8",
    )
    (path / "control.json").write_text(
        json.dumps({"workers": 0}),
        encoding="utf-8",
    )
    for state in ("claims", "done", "failed", "attempts"):
        (path / "state" / state).mkdir(parents=True)
    return path


def selfplay_job_directory(root, name, openings):
    path = root / name
    path.mkdir()
    (path / "job.json").write_text(
        json.dumps(
            {
                "format": JOB_FORMAT,
                "version": JOB_VERSION,
                "selected_openings": [{} for _ in range(openings)],
            }
        ),
        encoding="utf-8",
    )
    (path / "control.json").write_text(
        json.dumps({"workers": 0}),
        encoding="utf-8",
    )
    for state in ("claims", "done", "failed", "attempts"):
        (path / "state" / state).mkdir(parents=True)
    return path


class SchedulerTests(unittest.TestCase):
    def test_priority_preserves_minimums_and_splits_equal_tiers_by_weight(self):
        allocations = plan_worker_allocation(
            [
                WorkerDemand("high", 5, priority=10),
                WorkerDemand("low", 5, priority=0, min_workers=2),
            ],
            6,
        )
        weighted = plan_worker_allocation(
            [
                WorkerDemand("one", 10, weight=1),
                WorkerDemand("three", 10, weight=3),
            ],
            8,
        )

        self.assertEqual(allocations, {"high": 4, "low": 2})
        self.assertEqual(weighted, {"one": 2, "three": 6})

    def test_manifest_schedule_and_apply_update_live_worker_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job_directory(root, "high-job", 10)
            job_directory(root, "low-job", 10)
            manifest = root / "schedule.json"
            manifest.write_text(
                json.dumps(
                    {
                        "total_workers": 5,
                        "jobs": [
                            {
                                "key": "high",
                                "job_dir": "high-job",
                                "priority": 10,
                                "desired_workers": 4,
                            },
                            {
                                "key": "low",
                                "job_dir": "low-job",
                                "priority": 0,
                                "desired_workers": 4,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            report = schedule_manifest(manifest)
            apply_schedule(report)
            high = json.loads(
                (root / "high-job" / "control.json").read_text(encoding="utf-8")
            )
            low = json.loads(
                (root / "low-job" / "control.json").read_text(encoding="utf-8")
            )

        self.assertEqual(
            [row["allocated_workers"] for row in report["jobs"]],
            [4, 1],
        )
        self.assertEqual(high["workers"], 4)
        self.assertEqual(low["workers"], 1)

    def test_selfplay_job_uses_selected_openings_as_task_total(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selfplay_job_directory(root, "data-job", 7)
            manifest = root / "schedule.json"
            manifest.write_text(
                json.dumps(
                    {
                        "total_workers": 4,
                        "jobs": [
                            {
                                "key": "data",
                                "job_dir": "data-job",
                                "desired_workers": 9,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            report = schedule_manifest(manifest)

        row = report["jobs"][0]
        self.assertEqual(row["total_tasks"], 7)
        self.assertEqual(row["pending"], 7)
        self.assertEqual(row["allocated_workers"], 4)


if __name__ == "__main__":
    unittest.main()
