from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

from chinese_chess.openings.game_file import load_openings, opening_position
from chinese_chess.core.position import Position
from chinese_chess.training.resumable_selfplay import (
    JOB_FORMAT,
    JOB_VERSION,
    _JobLock,
    _claim_next,
    _counts,
    _finish_task,
    _input_digest,
    _job_fingerprint,
    _load_job,
    _next_generation,
    _opening_dict,
    _opening_from_dict,
    _read_control,
    _release_claims,
    _state_directory,
    _supervisor_alive,
    _task_filename,
    _write_control,
    finalize_job as finalize_selfplay_job,
    initialize_job as initialize_selfplay_job,
    job_status as selfplay_job_status,
    run_job as run_selfplay_job,
    set_worker_count,
)
from chinese_chess.search.root_perturbation import (
    DEFAULT_ROOT_PERTURBATION_CANDIDATES,
    DEFAULT_ROOT_PERTURBATION_MARGIN_CP,
    DEFAULT_ROOT_PERTURBATION_SEED,
    RootPerturbationConfig,
)
from chinese_chess.training.selfplay import (
    _ScheduledGame,
    _WorkerSettings,
    _WORKER_PLAYERS,
    _initialize_worker,
    DEFAULT_ENGINE,
    EngineConfig,
    GameSetup,
    balanced_opening_order,
    play_game,
)
from chinese_chess.training.shard_data import (
    append_packet,
    create_shard,
    read_shard,
    sha256_file,
    write_json_atomic,
)
from chinese_chess.training.training_data import DATASET_ROLES

SERVER_JOB_FORMAT = "chinese-chess-server-job"
SERVER_JOB_VERSION = 1


def _engine(value: dict) -> EngineConfig:
    model = value.get("nnue_model")
    return EngineConfig(
        str(value["name"]),
        None,
        str(Path(model).resolve()) if model else None,
    )


def _engine_dict(
    name: str,
    model: Optional[Path],
    depth: Optional[int] = None,
) -> dict:
    return {
        "name": name,
        "nnue_model": str(Path(model).resolve()) if model else None,
        "depth": depth,
    }


def _ordered_openings(openings_file: Path):
    openings = load_openings(Path(openings_file))
    return balanced_opening_order(openings)


def _write_new_job(job_dir: Path, kind: str, config: dict) -> dict:
    job_dir = Path(job_dir)
    if (job_dir / "job.json").exists():
        raise ValueError("job directory already contains a job")
    job_dir.mkdir(parents=True, exist_ok=True)
    payload = {"task_kind": kind, **config}
    job = {
        "format": JOB_FORMAT,
        "version": JOB_VERSION,
        "fingerprint": _job_fingerprint(payload),
        **payload,
    }
    write_json_atomic(job_dir / "job.json", job)
    for name in ("claims", "done", "failed", "attempts"):
        _state_directory(job_dir, name)
    (job_dir / "shards").mkdir(exist_ok=True)
    return job


def initialize_comparison(
    job_dir: Path,
    openings_file: Path,
    depth: int,
    max_plies: int,
    nodes_per_move: Optional[int],
    engine_a: dict,
    engine_b: dict,
    workers: int,
) -> dict:
    selected = _ordered_openings(openings_file)
    config = {
        "selected_openings": [_opening_dict(opening) for opening in selected],
        "depth": depth,
        "max_plies": max_plies,
        "nodes_per_move": nodes_per_move,
        "engine_a": engine_a,
        "engine_b": engine_b,
        "total_tasks": len(selected) * 2,
        "max_attempts": 3,
    }
    job = _write_new_job(job_dir, "comparison", config)
    _write_control(job_dir, workers)
    return job


def initialize_training(
    job_dir: Path,
    training_args: Sequence[str],
    workers: int = 1,
) -> dict:
    if workers != 1:
        raise ValueError("current training adapter is a single-slot job")
    config = {
        "training_args": list(training_args),
        "working_directory": str(Path.cwd().resolve()),
        "total_tasks": 1,
        "selected_openings": [],
        "max_attempts": 1,
    }
    job = _write_new_job(job_dir, "training", config)
    _write_control(job_dir, workers)
    return job


def _comparison_packet(
    job: dict,
    task_id: int,
    record,
) -> dict:
    opening_index = task_id // 2
    opening = job["selected_openings"][opening_index]
    a_is_red = task_id % 2 == 0
    a_side = "red" if a_is_red else "black"
    if record.winner is None:
        winner = None
    else:
        winner = "red" if record.winner == 0 else "black"
    return {
        "task_id": task_id,
        "pair_id": opening["name"],
        "variant": "standard" if a_is_red else "swapped",
        "opening_id": opening["name"],
        "a_side": a_side,
        "winner": winner,
        "reason": record.reason,
        "plies": len(record.moves),
        "engine_a": job["engine_a"]["name"],
        "engine_b": job["engine_b"]["name"],
        "a_depth": job["engine_a"].get("depth") or job["depth"],
        "b_depth": job["engine_b"].get("depth") or job["depth"],
        "a_nnue_fingerprint": _model_fingerprint(job["engine_a"]),
        "b_nnue_fingerprint": _model_fingerprint(job["engine_b"]),
    }


def _model_fingerprint(engine: dict) -> Optional[str]:
    if not engine.get("nnue_model"):
        return None
    # Hash the immutable weight file; model-level fingerprint is recorded in
    # the catalog builder for a compact duplicate check.
    return sha256_file(Path(engine["nnue_model"]))


def _comparison_worker_main(
    job_dir_text: str,
    slot: int,
    shard_text: str,
    supervisor_token: str,
) -> None:
    job_dir = Path(job_dir_text)
    job = _load_job(job_dir)
    if job.get("task_kind") != "comparison":
        raise ValueError("comparison worker received a different job type")
    openings = [_opening_from_dict(value) for value in job["selected_openings"]]
    config_a = _engine(job["engine_a"])
    config_b = _engine(job["engine_b"])
    settings = _WorkerSettings(
        int(job["depth"]),
        int(job["max_plies"]),
        job["nodes_per_move"],
        config_a,
        config_b,
        None,
    )
    _initialize_worker(settings)
    create_shard(Path(shard_text))
    total = len(openings) * 2
    with Path(shard_text).open("ab", buffering=0) as stream:
        while True:
            if not _supervisor_alive(job_dir, supervisor_token):
                return
            desired = int(_read_control(job_dir)["workers"])
            counts = _counts(job_dir, total)
            if not counts.get("pending", 0) and not counts.get("running", 0):
                return
            if slot > desired:
                time.sleep(0.5)
                continue
            claimed = _claim_next(job_dir, slot, total)
            if claimed is None:
                time.sleep(0.25)
                continue
            task_id, _ = claimed
            opening = openings[task_id // 2]
            a_is_red = task_id % 2 == 0
            red = config_a if a_is_red else config_b
            black = config_b if a_is_red else config_a
            setup = GameSetup(
                "compare-{:06d}-{}".format(task_id, opening.name),
                opening.name,
                opening.source,
                opening.reference,
                opening.family,
                "standard" if a_is_red else "swapped",
                opening.moves,
            )
            position = opening_position(opening)
            record = play_game(
                settings.depth,
                settings.max_plies,
                Position.from_fen(position.fen()),
                setup,
                _WORKER_PLAYERS[red],
                _WORKER_PLAYERS[black],
                settings.node_limit,
                red_depth=(
                    job["engine_a"].get("depth")
                    if a_is_red
                    else job["engine_b"].get("depth")
                ),
                black_depth=(
                    job["engine_b"].get("depth")
                    if a_is_red
                    else job["engine_a"].get("depth")
                ),
            )
            append_packet(stream, _comparison_packet(job, task_id, record))
            _finish_task(job_dir, task_id)


def _training_worker_main(
    job_dir_text: str,
    slot: int,
    shard_text: str,
    supervisor_token: str,
) -> None:
    job_dir = Path(job_dir_text)
    job = _load_job(job_dir)
    if job.get("task_kind") != "training":
        raise ValueError("training worker received a different job type")
    create_shard(Path(shard_text))
    with Path(shard_text).open("ab", buffering=0) as stream:
        while True:
            if not _supervisor_alive(job_dir, supervisor_token):
                return
            if slot > int(_read_control(job_dir)["workers"]):
                time.sleep(0.5)
                continue
            counts = _counts(job_dir, 1)
            if not counts.get("pending", 0) and not counts.get("running", 0):
                return
            claimed = _claim_next(job_dir, slot, 1)
            if claimed is None:
                time.sleep(0.25)
                continue
            task_id, attempt = claimed
            completed = subprocess.run(
                [sys.executable, "-m", "chinese_chess.nnue.training"]
                + list(job["training_args"]),
                cwd=job["working_directory"],
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            log_path = job_dir / "training-attempt-{}.log".format(attempt)
            log_path.write_text(completed.stdout, encoding="utf-8")
            if completed.returncode != 0:
                (job_dir / "training-attempt-{}.err".format(attempt)).write_text(
                    completed.stderr,
                    encoding="utf-8",
                )
                raise RuntimeError("training command failed")
            append_packet(
                stream,
                {
                    "task_id": task_id,
                    "exit_code": completed.returncode,
                    "log": log_path.name,
                },
            )
            _finish_task(job_dir, task_id)


def _worker_main(
    job_dir_text: str,
    slot: int,
    shard_text: str,
    supervisor_token: str,
) -> None:
    job = _load_job(Path(job_dir_text))
    if job.get("task_kind") == "comparison":
        _comparison_worker_main(
            job_dir_text,
            slot,
            shard_text,
            supervisor_token,
        )
    elif job.get("task_kind") == "training":
        _training_worker_main(
            job_dir_text,
            slot,
            shard_text,
            supervisor_token,
        )
    else:
        raise ValueError("unsupported server job kind")


def _spawn(job_dir: Path, slot: int, token: str) -> multiprocessing.Process:
    path = job_dir / "shards" / "worker-{:06d}-g{:04d}.shard".format(
        slot,
        _next_generation(job_dir, slot),
    )
    process = multiprocessing.get_context("spawn").Process(
        target=_worker_main,
        args=(str(job_dir), slot, str(path), token),
    )
    process.start()
    return process


def _job_total(job: dict) -> int:
    return int(job["total_tasks"])


def run_job(job_dir: Path, workers: Optional[int] = None) -> dict:
    job_dir = Path(job_dir).resolve()
    job = _load_job(job_dir)
    if workers is not None:
        _write_control(job_dir, workers)
    (job_dir / "shards").mkdir(exist_ok=True)
    with _JobLock(job_dir) as lock:
        processes = {}
        try:
            _release_claims(job_dir, 0)
            while True:
                for slot, process in list(processes.items()):
                    if process.is_alive():
                        continue
                    process.join()
                    _release_claims(job_dir, int(job["max_attempts"]), slot)
                    del processes[slot]
                counts = _counts(job_dir, _job_total(job))
                if counts.get("failed", 0):
                    raise RuntimeError("job task failed after retry limit")
                if not counts.get("pending", 0) and not counts.get("running", 0):
                    for process in processes.values():
                        process.join(timeout=10.0)
                        if process.is_alive():
                            process.terminate()
                            process.join()
                    break
                desired = int(_read_control(job_dir)["workers"])
                for slot in range(1, desired + 1):
                    if slot not in processes:
                        processes[slot] = _spawn(job_dir, slot, lock.token)
                time.sleep(0.5)
        finally:
            for process in processes.values():
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5.0)
    return finalize_job(job_dir)


def comparison_summary(packets: dict) -> dict:
    wins = losses = draws = unresolved = 0
    by_side = {
        "red": {"wins": 0, "losses": 0, "draws": 0, "unresolved": 0},
        "black": {"wins": 0, "losses": 0, "draws": 0, "unresolved": 0},
    }
    pairs = {}
    for task_id in sorted(packets):
        packet = packets[task_id]
        pairs.setdefault(packet["pair_id"], []).append(packet)
        side = packet["a_side"]
        winner = packet["winner"]
        bucket = by_side[side]
        if winner is None:
            if packet["reason"] == "unresolved":
                unresolved += 1
                bucket["unresolved"] += 1
            else:
                draws += 1
                bucket["draws"] += 1
        elif winner == side:
            wins += 1
            bucket["wins"] += 1
        else:
            losses += 1
            bucket["losses"] += 1
    complete_pairs = sum(len(values) == 2 for values in pairs.values())
    decided = wins + losses + draws
    a_score = wins + 0.5 * draws
    return {
        "completed_games": len(packets),
        "complete_pairs": complete_pairs,
        "A": {
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "unresolved": unresolved,
            "score_rate_excluding_unresolved": (
                a_score / decided if decided else None
            ),
            "score_rate_unresolved_half": (
                (a_score + 0.5 * unresolved) / len(packets)
                if packets
                else None
            ),
        },
        "by_side": by_side,
        "policy": "No dataset is modified; unresolved games are reported separately.",
    }


def finalize_job(job_dir: Path) -> dict:
    job_dir = Path(job_dir)
    job = _load_job(job_dir)
    counts = _counts(job_dir, _job_total(job))
    if counts.get("pending", 0) or counts.get("running", 0) or counts.get("failed", 0):
        raise RuntimeError("cannot finalize unfinished server job")
    packets = {}
    shards = []
    for path in sorted((job_dir / "shards").glob("*.shard")):
        contents = read_shard(path)
        shards.append({
            "path": str(path.relative_to(job_dir)).replace("\\", "/"),
            "sha256": sha256_file(path),
            "complete_packets": len(contents.packets),
            "warnings": list(contents.warnings),
        })
        for packet in contents.packets:
            packets.setdefault(int(packet["task_id"]), packet)
    if job["task_kind"] == "comparison":
        report = {
            "format": "chinese-chess-comparison-catalog",
            "version": 1,
            "job_fingerprint": job["fingerprint"],
            "settings": {
                "depth": job["depth"],
                "max_plies": job["max_plies"],
                "nodes_per_move": job["nodes_per_move"],
                "engine_a": job["engine_a"],
                "engine_b": job["engine_b"],
            },
            "summary": comparison_summary(packets),
            "games": [packets[key] for key in sorted(packets)],
            "shards": shards,
        }
        write_json_atomic(job_dir / "result.catalog.json", report)
        return report["summary"]
    report = {
        "format": "chinese-chess-training-job-result",
        "version": 1,
        "job_fingerprint": job["fingerprint"],
        "summary": {"completed_tasks": len(packets)},
        "results": [packets[key] for key in sorted(packets)],
        "shards": shards,
    }
    write_json_atomic(job_dir / "result.catalog.json", report)
    return report["summary"]


_comparison_summary = comparison_summary


def _positive(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified server job launcher")
    commands = parser.add_subparsers(dest="command", required=True)
    compare = commands.add_parser("comparison")
    compare.add_argument("job_dir", type=Path)
    compare.add_argument("--openings-file", type=Path, required=True)
    compare.add_argument("--depth", type=_positive, default=4)
    compare.add_argument("--max-plies", type=_positive, default=300)
    compare.add_argument("--nodes-per-move", type=_positive)
    compare.add_argument("--a-name", default="candidate")
    compare.add_argument("--a-nnue-model", type=Path)
    compare.add_argument("--a-depth", type=_positive)
    compare.add_argument("--b-name", default="builtin")
    compare.add_argument("--b-nnue-model", type=Path)
    compare.add_argument("--b-depth", type=_positive)
    compare.add_argument("--workers", type=int, default=40)
    train = commands.add_parser("training")
    train.add_argument("job_dir", type=Path)
    train.add_argument("training_args", nargs=argparse.REMAINDER)
    for name in ("resume", "set-workers", "status"):
        command = commands.add_parser(name)
        command.add_argument("job_dir", type=Path)
        if name in ("resume", "set-workers"):
            command.add_argument("workers", type=int)
    data = commands.add_parser("data")
    data.add_argument("job_dir", type=Path)
    data.add_argument("--openings-file", type=Path, required=True)
    data.add_argument(
        "--dataset-role",
        choices=DATASET_ROLES,
        required=True,
    )
    data.add_argument("--depth", type=_positive, default=4)
    data.add_argument("--max-plies", type=_positive, default=300)
    data.add_argument("--workers", type=int, default=40)
    data.add_argument(
        "--root-perturbation",
        action="store_true",
        help="enable bounded root-move perturbation for generated games",
    )
    data.add_argument(
        "--root-perturbation-seed",
        type=int,
        default=DEFAULT_ROOT_PERTURBATION_SEED,
    )
    data.add_argument(
        "--root-perturbation-margin-cp",
        type=int,
        default=DEFAULT_ROOT_PERTURBATION_MARGIN_CP,
    )
    data.add_argument(
        "--root-perturbation-candidates",
        type=int,
        default=DEFAULT_ROOT_PERTURBATION_CANDIDATES,
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "comparison":
        initialize_comparison(
            args.job_dir,
            args.openings_file,
            args.depth,
            args.max_plies,
            args.nodes_per_move,
            _engine_dict(args.a_name, args.a_nnue_model, args.a_depth),
            _engine_dict(args.b_name, args.b_nnue_model, args.b_depth),
            args.workers,
        )
        result = run_job(args.job_dir)
    elif args.command == "data":
        root_perturbation = RootPerturbationConfig(
            enabled=args.root_perturbation,
            seed=args.root_perturbation_seed,
            score_margin_cp=args.root_perturbation_margin_cp,
            candidate_limit=args.root_perturbation_candidates,
        )
        root_perturbation.validate()
        initialize_selfplay_job(
            args.job_dir,
            args.openings_file,
            args.dataset_role,
            args.depth,
            args.max_plies,
            None,
            args.workers,
            root_perturbation,
        )
        result = run_selfplay_job(args.job_dir)
    elif args.command == "training":
        initialize_training(args.job_dir, args.training_args)
        result = run_job(args.job_dir)
    elif args.command == "resume":
        job = _load_job(args.job_dir)
        if "task_kind" in job:
            result = run_job(args.job_dir, args.workers)
        else:
            result = run_selfplay_job(args.job_dir, args.workers)
    elif args.command == "set-workers":
        set_worker_count(args.job_dir, args.workers)
        print("workers={}".format(args.workers))
        return 0
    else:
        job = _load_job(args.job_dir)
        if "task_kind" in job:
            counts = _counts(args.job_dir, _job_total(job))
            result = {"counts": counts}
        else:
            result = selfplay_job_status(args.job_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
