from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional, Sequence

from chinese_chess.training.shard_data import (
    read_shard,
    sample_from_dict,
    sha256_file,
    write_json_atomic,
)
from chinese_chess.training.training_data import (
    DATASET_ROLES,
    TrainingDataReader,
    TrainingSample,
    position_key,
    write_training_data,
)

VIEW_NAME = "outcome_plus_minus_one_only"


def _task_ids_digest(task_ids: Iterable[int]) -> str:
    digest = hashlib.sha256()
    for task_id in task_ids:
        digest.update("{}\n".format(task_id).encode("ascii"))
    return digest.hexdigest()


def _stream_view_samples(
    job_dir: Path,
) -> tuple[list[int], list[TrainingSample], Counter[int], int, list[str]]:
    seen_tasks: set[int] = set()
    task_ids: list[int] = []
    selected: list[tuple[int, TrainingSample]] = []
    raw_outcomes: Counter[int] = Counter()
    raw_samples = 0
    warnings: list[str] = []
    for path in sorted((job_dir / "shards").glob("*.shard")):
        contents = read_shard(path)
        warnings.extend(
            "{}: {}".format(path.name, warning)
            for warning in contents.warnings
        )
        for packet in contents.packets:
            task_id = int(packet["task_id"])
            if task_id in seen_tasks:
                continue
            seen_tasks.add(task_id)
            task_ids.append(task_id)
            packet_labeled = bool(
                packet.get("outcome_labeled", packet.get("winner") is not None)
            )
            for item in packet["samples"]:
                raw_samples += 1
                outcome = int(item["outcome"])
                raw_outcomes[outcome] += 1
                if packet_labeled and outcome in (-1, 1):
                    selected.append(
                        (
                            task_id,
                            sample_from_dict(item, outcome_labeled=True),
                        )
                    )
    selected.sort(key=lambda entry: entry[0])
    task_ids.sort()
    return (
        task_ids,
        [sample for _, sample in selected],
        raw_outcomes,
        raw_samples,
        warnings,
    )


def _compare_positions(
    reference_bin: Path,
    samples: Sequence[TrainingSample],
) -> dict:
    reader = TrainingDataReader(reference_bin)
    reader.verify_integrity()
    reference_keys = {position_key(sample) for sample in reader}
    new_keys = {position_key(sample) for sample in samples}
    unseen = new_keys - reference_keys
    return {
        "reference_bin": str(reference_bin),
        "reference_unique_positions": len(reference_keys),
        "new_unique_positions": len(new_keys),
        "new_positions_not_in_reference": len(unseen),
        "new_position_fraction": (
            len(unseen) / len(new_keys) if new_keys else None
        ),
    }


def build_outcome_view(
    job_dir: Path,
    output: Path,
    dataset_role: str = "train",
    compare_bin: Optional[Path] = None,
) -> dict:
    job_dir = Path(job_dir).resolve()
    output = Path(output)
    if dataset_role not in DATASET_ROLES:
        raise ValueError("unsupported dataset role: {}".format(dataset_role))
    job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    task_ids, samples, raw_outcomes, raw_samples, warnings = (
        _stream_view_samples(job_dir)
    )

    metadata = {
        "dataset_role": dataset_role,
        "source_job_directory": str(job_dir),
        "source_job_fingerprint": job["fingerprint"],
        "source_depth": job["depth"],
        "source_max_plies": job["max_plies"],
        "source_nodes_per_move": job.get("nodes_per_move"),
        "source_engines": job.get("engines"),
        "source_search_profile": job.get("search_profile"),
        "source_nnue_model": job.get("nnue_model"),
        "source_nnue_model_sha256": job.get("nnue_model_sha256"),
        "source_external_engine": job.get("external_engine"),
        "source_root_perturbation": job.get("root_perturbation"),
        "view": VIEW_NAME,
        "snapshot_games": len(task_ids),
        "snapshot_task_ids_sha256": _task_ids_digest(task_ids),
        "raw_sample_occurrences": raw_samples,
        "raw_outcome_counts": {
            str(key): raw_outcomes[key] for key in sorted(raw_outcomes)
        },
        "selected_plus_minus_one_samples": len(samples),
        "snapshot_complete": (job_dir / "dataset.catalog.json").is_file(),
        "source_shard_read_warnings": len(warnings),
    }
    count = write_training_data(output, samples, metadata)
    reader = TrainingDataReader(output)
    reader.verify_integrity()
    if reader.record_count != count or count != len(samples):
        raise RuntimeError("outcome-only training view record count mismatch")

    summary = {
        "output": str(output),
        "dataset_role": dataset_role,
        "sha256": sha256_file(output),
        "bytes": output.stat().st_size,
        "samples": count,
        "snapshot_games": len(task_ids),
        "snapshot_complete": metadata["snapshot_complete"],
        "source_engines": metadata["source_engines"],
        "source_search_profile": metadata["source_search_profile"],
        "source_nnue_model": metadata["source_nnue_model"],
        "source_nnue_model_sha256": metadata["source_nnue_model_sha256"],
        "source_external_engine": metadata["source_external_engine"],
        "raw_samples": raw_samples,
        "raw_outcome_counts": metadata["raw_outcome_counts"],
        "source_shard_read_warnings": len(warnings),
        "warning_examples": warnings[:20],
    }
    if compare_bin is not None:
        summary["position_comparison"] = _compare_positions(
            Path(compare_bin),
            samples,
        )
    manifest_path = Path(str(output) + ".manifest.json")
    write_json_atomic(manifest_path, summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Derive a deterministic outcome +/-1 training view from a "
            "durable self-play job"
        )
    )
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dataset-role",
        choices=DATASET_ROLES,
        default="train",
    )
    parser.add_argument("--compare-bin", type=Path)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    summary = build_outcome_view(
        args.job_dir,
        args.output,
        args.dataset_role,
        args.compare_bin,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
