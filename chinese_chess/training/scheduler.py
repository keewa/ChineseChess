from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from chinese_chess.training.resumable_selfplay import (
    JOB_FORMAT,
    JOB_VERSION,
    _counts,
    set_worker_count,
)
from chinese_chess.training.shard_data import write_json_atomic

SCHEDULE_FORMAT = "chinese-chess-worker-schedule"
SCHEDULE_VERSION = 1


@dataclass(frozen=True)
class WorkerDemand:
    key: str
    desired_workers: int
    priority: int = 0
    weight: float = 1.0
    min_workers: int = 0


def _weighted_grants(
    requests: Sequence[WorkerDemand],
    allocations: dict[str, int],
    available: int,
) -> dict[str, int]:
    grants = {request.key: 0 for request in requests}
    total_weight = sum(request.weight for request in requests)
    fractions = {}
    for request in requests:
        headroom = request.desired_workers - allocations[request.key]
        share = available * request.weight / total_weight
        floors = int(math.floor(share))
        grants[request.key] = min(headroom, floors)
        fractions[request.key] = share - floors
    leftover = available - sum(grants.values())
    while leftover > 0:
        candidates = [
            request
            for request in requests
            if grants[request.key]
            < request.desired_workers - allocations[request.key]
        ]
        if not candidates:
            break
        candidates.sort(
            key=lambda request: (-fractions[request.key], request.key)
        )
        progressed = False
        for request in candidates:
            if leftover <= 0:
                break
            grants[request.key] += 1
            leftover -= 1
            progressed = True
        if not progressed:
            break
    return grants


def plan_worker_allocation(
    demands: Sequence[WorkerDemand],
    total_workers: int,
) -> dict[str, int]:
    if total_workers < 0:
        raise ValueError("total_workers must not be negative")
    seen = set()
    for request in demands:
        if request.key in seen:
            raise ValueError("duplicate demand key: {}".format(request.key))
        seen.add(request.key)
        if request.desired_workers < 0:
            raise ValueError("desired_workers must not be negative")
        if request.min_workers < 0:
            raise ValueError("min_workers must not be negative")
        if request.min_workers > request.desired_workers:
            raise ValueError("min_workers exceeds desired_workers")
        if request.weight <= 0:
            raise ValueError("weight must be positive")

    allocations = {request.key: 0 for request in demands}
    remaining = total_workers
    ordered = sorted(demands, key=lambda request: (-request.priority, request.key))
    for request in ordered:
        reserved = min(
            request.min_workers,
            request.desired_workers,
            remaining,
        )
        allocations[request.key] = reserved
        remaining -= reserved

    for priority in sorted({request.priority for request in demands}, reverse=True):
        if remaining <= 0:
            break
        tier = [
            request
            for request in demands
            if request.priority == priority
            and request.desired_workers > allocations[request.key]
        ]
        while remaining > 0 and tier:
            headroom = sum(
                request.desired_workers - allocations[request.key]
                for request in tier
            )
            available = min(remaining, headroom)
            grants = _weighted_grants(tier, allocations, available)
            assigned = sum(grants.values())
            if assigned == 0:
                break
            for key, value in grants.items():
                allocations[key] += value
            remaining -= assigned
            tier = [
                request
                for request in tier
                if request.desired_workers > allocations[request.key]
            ]
    return allocations


def inspect_job(job_dir: Path) -> dict:
    job_dir = Path(job_dir)
    job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    if (
        job.get("format") != JOB_FORMAT
        or job.get("version") != JOB_VERSION
    ):
        raise ValueError("unsupported durable job: {}".format(job_dir))
    if "total_tasks" in job:
        total = int(job["total_tasks"])
    else:
        total = len(job["selected_openings"])
    counts = _counts(job_dir, total)
    control_path = job_dir / "control.json"
    current_workers = 0
    if control_path.is_file():
        current_workers = int(
            json.loads(control_path.read_text(encoding="utf-8")).get(
                "workers",
                0,
            )
        )
    active = (counts.get("pending", 0) + counts.get("running", 0)) > 0
    return {
        "total_tasks": total,
        "done": counts.get("done", 0),
        "running": counts.get("running", 0),
        "pending": counts.get("pending", 0),
        "failed": counts.get("failed", 0),
        "current_workers": current_workers,
        "active": active,
        "complete": total > 0
        and counts.get("done", 0) == total
        and counts.get("failed", 0) == 0,
    }


def load_manifest(path: Path) -> dict:
    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("schedule manifest must be an object")
    if "total_workers" not in manifest or not isinstance(
        manifest.get("jobs"),
        list,
    ):
        raise ValueError("schedule manifest requires total_workers and jobs")
    return manifest


def schedule_manifest(manifest_path: Path) -> dict:
    manifest_path = Path(manifest_path)
    manifest = load_manifest(manifest_path)
    total_workers = int(manifest["total_workers"])
    demands = []
    rows = []
    seen = set()
    for value in manifest["jobs"]:
        if not isinstance(value, dict) or "key" not in value or "job_dir" not in value:
            raise ValueError("each scheduled job requires key and job_dir")
        key = str(value["key"])
        if key in seen:
            raise ValueError("duplicate scheduled job: {}".format(key))
        seen.add(key)
        raw_dir = Path(value["job_dir"])
        job_dir = (
            raw_dir
            if raw_dir.is_absolute()
            else (manifest_path.parent / raw_dir).resolve()
        )
        progress = inspect_job(job_dir)
        available_tasks = progress["pending"] + progress["running"]
        if progress["active"] and progress["failed"] == 0:
            if value.get("desired_workers") is not None:
                desired = int(value["desired_workers"])
            elif value.get("max_workers") is not None:
                desired = int(value["max_workers"])
            else:
                desired = available_tasks
            if value.get("max_workers") is not None:
                desired = min(desired, int(value["max_workers"]))
            desired = max(0, min(desired, available_tasks))
        else:
            desired = 0
        minimum = min(int(value.get("min_workers", 0)), desired)
        demand = WorkerDemand(
            key,
            desired,
            int(value.get("priority", 0)),
            float(value.get("weight", 1.0)),
            minimum,
        )
        demands.append(demand)
        rows.append(
            {
                "key": key,
                "job_dir": str(job_dir),
                **progress,
                "desired_workers": desired,
                "allocated_workers": 0,
                "changed": False,
            }
        )
    allocations = plan_worker_allocation(demands, total_workers)
    for row in rows:
        row["allocated_workers"] = allocations[row["key"]]
        row["changed"] = (
            row["allocated_workers"] != row["current_workers"]
        )
    return {
        "format": SCHEDULE_FORMAT,
        "version": SCHEDULE_VERSION,
        "total_workers": total_workers,
        "allocated_workers": sum(allocations.values()),
        "all_idle": not any(
            row["active"] and row["failed"] == 0 for row in rows
        ),
        "jobs": rows,
    }


def apply_schedule(report: dict) -> dict:
    for row in report["jobs"]:
        if not row["changed"]:
            continue
        set_worker_count(Path(row["job_dir"]), row["allocated_workers"])
        row["current_workers"] = row["allocated_workers"]
        row["changed"] = False
    return report


def run_scheduler(
    manifest_path: Path,
    apply: bool = False,
    watch: Optional[float] = None,
) -> dict:
    if watch is not None and watch <= 0:
        raise ValueError("watch interval must be positive")
    while True:
        report = schedule_manifest(manifest_path)
        if apply:
            apply_schedule(report)
        if watch is None or report["all_idle"]:
            return report
        time.sleep(watch)


def _nonnegative(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Allocate a worker budget across initialized durable jobs "
            "according to priority, weight and live progress"
        )
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--watch", type=float)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.watch is not None and not args.apply:
        raise SystemExit("--watch requires --apply")
    report = run_scheduler(args.manifest, args.apply, args.watch)
    if args.output is not None:
        write_json_atomic(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
