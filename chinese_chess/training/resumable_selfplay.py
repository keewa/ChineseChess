from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import time
from pathlib import Path
from typing import List, Optional, Sequence

from chinese_chess.openings.game_file import Opening, load_openings, opening_position
from chinese_chess.core.position import Position
from chinese_chess.search.root_perturbation import (
    ROOT_PERTURBATION_CANDIDATES,
    ROOT_PERTURBATION_MARGIN_CP,
    DEFAULT_ROOT_PERTURBATION_SEED,
    RootPerturbationConfig,
)
from chinese_chess.core.rules import RULESET_SIMPLIFIED
from chinese_chess.training.external_uci import (
    ExternalEngineConfig,
    ExternalUciPlayer,
)
from chinese_chess.training.selfplay import (
    EngineConfig,
    _ScheduledGame,
    _WorkerSettings,
    _WORKER_PLAYERS,
    _initialize_worker,
    all_training_samples,
    DEFAULT_ENGINE,
    GameSetup,
    balanced_opening_order,
    play_game,
)
from chinese_chess.training.shard_data import (
    append_packet,
    build_catalog_document,
    create_shard,
    diagnose_packets,
    read_shard,
    sample_to_dict,
    sha256_file,
    write_json_atomic,
)
from chinese_chess.training.training_data import (
    DATASET_ROLES,
    OUTCOME_DRAW,
    OUTCOME_LOSS,
    OUTCOME_WIN,
)

JOB_FORMAT = "chinese-chess-resumable-selfplay"
JOB_VERSION = 2
CATALOG_NAME = "dataset.catalog.json"
DIAGNOSTICS_NAME = "diagnostics.json"


def _opening_dict(opening: Opening) -> dict:
    return {
        "name": opening.name,
        "moves": list(opening.moves),
        "fen": opening.fen,
        "source": opening.source,
        "reference": opening.reference,
        "family": opening.family,
    }


def _opening_from_dict(value: dict) -> Opening:
    return Opening(
        str(value["name"]),
        tuple(str(move) for move in value["moves"]),
        str(value["fen"]),
        str(value["source"]),
        str(value["reference"]),
        str(value["family"]),
    )


def _input_digest(path: Path) -> str:
    path = Path(path)
    if path.is_file():
        return sha256_file(path)
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*.json")):
        if not child.is_file():
            continue
        digest.update(str(child.relative_to(path)).replace("\\", "/").encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(child).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _job_fingerprint(config: dict) -> str:
    payload = json.dumps(
        config,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _state_directory(job_dir: Path, name: str) -> Path:
    path = Path(job_dir) / "state" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _task_filename(task_id: int) -> str:
    return "task-{:06d}".format(task_id)


def _external_engine_definition(config: ExternalEngineConfig) -> dict:
    path = Path(config.path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    working_directory = (
        Path(config.working_directory).resolve()
        if config.working_directory is not None
        else path.parent
    )
    if not working_directory.is_dir():
        raise FileNotFoundError(working_directory)
    if config.hash_mb < 1 or config.threads < 1:
        raise ValueError("hash_mb and threads must be positive")
    name = config.name or path.stem
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "working_directory": str(working_directory),
        "name": name,
        "hash_mb": int(config.hash_mb),
        "threads": int(config.threads),
    }


def initialize_job(
    job_dir: Path,
    openings_file: Path,
    dataset_role: str,
    depth: int,
    max_plies: int,
    nodes_per_move: Optional[int],
    workers: int,
    root_perturbation: Optional[RootPerturbationConfig] = None,
    nnue_model: Optional[Path] = None,
    external_engine: Optional[ExternalEngineConfig] = None,
) -> dict:
    if depth < 1 or max_plies < 1 or workers < 0:
        raise ValueError("depth, max_plies and workers are out of range")
    if nodes_per_move is not None and nodes_per_move < 1:
        raise ValueError("nodes_per_move must be positive")
    if dataset_role not in DATASET_ROLES:
        raise ValueError("unsupported dataset role")
    if nnue_model is not None and external_engine is not None:
        raise ValueError("choose either an NNUE model or an external engine")
    if root_perturbation is not None:
        root_perturbation.validate()
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    job_path = job_dir / "job.json"
    requested_model = str(Path(nnue_model).resolve()) if nnue_model else None
    requested_external = (
        _external_engine_definition(external_engine)
        if external_engine is not None
        else None
    )
    if job_path.exists():
        job = json.loads(job_path.read_text(encoding="utf-8"))
        if job.get("format") != JOB_FORMAT or job.get("version") != JOB_VERSION:
            raise ValueError("unsupported existing job")
        if job.get("nnue_model") != requested_model:
            raise ValueError("existing job uses a different evaluator")
        if job.get("external_engine") != requested_external:
            raise ValueError("existing job uses a different evaluator")
        if "workers" in _read_control(job_dir):
            set_worker_count(job_dir, workers)
        else:
            _write_control(job_dir, workers)
        return job

    model_path = Path(requested_model) if requested_model else None
    if model_path is not None and not model_path.is_file():
        raise FileNotFoundError(model_path)
    openings = load_openings(Path(openings_file))
    selected = balanced_opening_order(openings)
    if requested_external is not None:
        engine = EngineConfig(str(requested_external["name"]), None, None)
    elif model_path is not None:
        engine = EngineConfig("nnue-" + model_path.stem, None, str(model_path))
    else:
        engine = DEFAULT_ENGINE
    if requested_external is not None:
        search_profile = "external_uci_v1"
    elif model_path is not None:
        search_profile = "nnue_search_v1"
    else:
        search_profile = "baseline_search_v1"
    config = {
        "openings_file_sha256": _input_digest(Path(openings_file)),
        "dataset_role": dataset_role,
        "selected_openings": [_opening_dict(opening) for opening in selected],
        "depth": depth,
        "max_plies": max_plies,
        "nodes_per_move": nodes_per_move,
        "engines": {
            "red": engine.identifier,
            "black": engine.identifier,
        },
        "search_profile": search_profile,
        "ruleset": RULESET_SIMPLIFIED,
        "max_attempts": 3,
    }
    if root_perturbation is not None and root_perturbation.enabled:
        config["root_perturbation"] = root_perturbation.as_dict()
    if model_path is not None:
        config["nnue_model"] = str(model_path)
        config["nnue_model_sha256"] = sha256_file(model_path)
    if requested_external is not None:
        config["external_engine"] = requested_external
    fingerprint = _job_fingerprint(config)
    job = {
        "format": JOB_FORMAT,
        "version": JOB_VERSION,
        "fingerprint": fingerprint,
        **config,
    }
    # Write the immutable definition before creating the ledger.
    write_json_atomic(job_path, job)
    for name in ("claims", "done", "failed", "attempts"):
        _state_directory(job_dir, name)
    _write_control(job_dir, workers)
    return job


def _load_job(job_dir: Path) -> dict:
    job = json.loads((Path(job_dir) / "job.json").read_text(encoding="utf-8"))
    if job.get("format") != JOB_FORMAT or job.get("version") != JOB_VERSION:
        raise ValueError("unsupported durable selfplay job")
    return job


def _control_path(job_dir: Path) -> Path:
    return Path(job_dir) / "control.json"


def _read_control(job_dir: Path) -> dict:
    return json.loads(_control_path(job_dir).read_text(encoding="utf-8"))


def _write_control(job_dir: Path, workers: int) -> None:
    if workers < 0 or workers > 4096:
        raise ValueError("worker count must be between 0 and 4096")
    write_json_atomic(
        _control_path(job_dir),
        {
            "workers": workers,
            "updated_ns": time.time_ns(),
        },
    )


def set_worker_count(job_dir: Path, workers: int) -> None:
    job_dir = Path(job_dir)
    _load_job(job_dir)
    _write_control(job_dir, workers)


def _counts(job_dir: Path, total: int) -> dict:
    count = lambda name: len(list((job_dir / "state" / name).glob("task-*")))
    done = count("done")
    failed = count("failed")
    running = len(list((job_dir / "state" / "claims").glob("*.claim")))
    result = {
        "done": done,
        "running": running,
        "pending": max(0, total - done - failed - running),
    }
    if failed:
        result["failed"] = failed
    return result


def _claim_next(
    job_dir: Path,
    slot: int,
    total: int,
) -> Optional[tuple]:
    state = job_dir / "state"
    for task_id in range(total):
        name = _task_filename(task_id)
        if (state / "done" / name).exists() or (state / "failed" / name).exists():
            continue
        claim = state / "claims" / (name + ".claim")
        try:
            descriptor = os.open(
                str(claim),
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o600,
            )
        except FileExistsError:
            continue
        attempt_path = state / "attempts" / name
        try:
            previous = int(
                json.loads(
                    attempt_path.read_text(encoding="ascii")
                )["attempts"]
            )
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            previous = 0
        attempt = previous + 1
        write_json_atomic(attempt_path, {"attempts": attempt})
        with os.fdopen(descriptor, "w", encoding="ascii") as stream:
            json.dump(
                {"slot": slot, "pid": os.getpid(), "attempt": attempt},
                stream,
            )
        return task_id, attempt
    return None


def _finish_task(job_dir: Path, task_id: int) -> None:
    name = _task_filename(task_id)
    write_json_atomic(
        job_dir / "state" / "done" / name,
        {"completed_ns": time.time_ns()},
    )
    (job_dir / "state" / "claims" / (name + ".claim")).unlink(missing_ok=True)


def _release_claims(
    job_dir: Path,
    max_attempts: int,
    slot: Optional[int] = None,
) -> None:
    state = job_dir / "state"
    for claim in (state / "claims").glob("*.claim"):
        try:
            owner = json.loads(claim.read_text(encoding="ascii"))
        except (OSError, json.JSONDecodeError):
            owner = {}
        if slot is not None and int(owner.get("slot", -1)) != slot:
            continue
        attempt = int(owner.get("attempt", 0))
        name = claim.name[:-len(".claim")]
        if max_attempts > 0 and attempt >= max_attempts:
            write_json_atomic(
                state / "failed" / name,
                {"attempts": attempt},
            )
        claim.unlink(missing_ok=True)


def _process_exists(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        open_process = kernel32.OpenProcess
        open_process.argtypes = (
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        )
        open_process.restype = wintypes.HANDLE
        get_exit_code_process = kernel32.GetExitCodeProcess
        get_exit_code_process.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.DWORD),
        )
        get_exit_code_process.restype = wintypes.BOOL
        close_handle = kernel32.CloseHandle
        close_handle.argtypes = (wintypes.HANDLE,)
        close_handle.restype = wintypes.BOOL

        handle = open_process(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5
        try:
            exit_code = wintypes.DWORD()
            if not get_exit_code_process(handle, ctypes.byref(exit_code)):
                return True
            return exit_code.value == 259
        finally:
            close_handle(handle)
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _supervisor_alive(job_dir: Path, token: str) -> bool:
    try:
        lock = json.loads(
            (job_dir / "supervisor.lock").read_text(encoding="ascii")
        )
        if lock.get("token") != token:
            return False
        return _process_exists(int(lock["pid"]))
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def _packet_for_record(task_id: int, opening: Opening, record) -> dict:
    samples = list(all_training_samples(record))
    if record.reason == "unresolved":
        result = "unresolved"
    elif record.winner is None:
        result = "draw"
    elif record.winner == 0:
        result = "red"
    else:
        result = "black"
    packet = {
        "task_id": task_id,
        "opening_id": opening.name,
        "opening_family": opening.family or "unclassified",
        "game_id": record.game_id,
        "reason": record.reason,
        "winner": record.winner,
        "result": result,
        "formal_data_eligible": record.formal_data_eligible,
        "touched_simplified_rule": record.touched_simplified_rule,
        "outcome_labeled": record.reason != "unresolved",
        "search_label_scope": (
            "rule_sensitive"
            if record.touched_simplified_rule
            or record.reason in {"natural_limit_draw", "repetition_draw"}
            else "standard"
        ),
        "samples": [
            sample_to_dict(sample) for sample in samples
        ],
    }
    if record.root_perturbation is not None:
        packet["root_perturbation"] = record.root_perturbation.as_dict()
    return packet


def _worker_main(
    job_dir_text: str,
    slot: int,
    shard_text: str,
    supervisor_token: str,
) -> None:
    job_dir = Path(job_dir_text)
    job = _load_job(job_dir)
    openings = [_opening_from_dict(value) for value in job["selected_openings"]]
    engine = DEFAULT_ENGINE
    external_player: Optional[ExternalUciPlayer] = None
    external = job.get("external_engine")
    if external:
        executable = Path(external["path"])
        if not executable.is_file():
            raise FileNotFoundError(executable)
        expected_sha256 = external.get("sha256")
        if expected_sha256 and sha256_file(executable) != expected_sha256:
            raise RuntimeError(
                "external engine changed after the job was created"
            )
        engine = EngineConfig(str(external["name"]), (str(executable),), None)
        external_player = ExternalUciPlayer(
            engine,
            Path(external["working_directory"]),
            int(external.get("hash_mb", 16)),
            int(external.get("threads", 1)),
        )
    else:
        model_path = job.get("nnue_model")
        if model_path:
            model = Path(model_path)
            if not model.is_file():
                raise FileNotFoundError(model)
            expected_sha256 = job.get("nnue_model_sha256")
            if expected_sha256 and sha256_file(model) != expected_sha256:
                raise RuntimeError(
                    "NNUE model changed after the job was created"
                )
            engine = EngineConfig("nnue-" + model.stem, None, str(model))
    root_perturbation = RootPerturbationConfig.from_dict(
        job.get("root_perturbation")
    )
    settings = _WorkerSettings(
        int(job["depth"]),
        int(job["max_plies"]),
        job["nodes_per_move"],
        engine,
        engine,
        None,
        root_perturbation,
    )
    if external_player is None:
        _initialize_worker(settings)
    create_shard(Path(shard_text))
    try:
        with Path(shard_text).open("ab", buffering=0) as stream:
            while True:
                if not _supervisor_alive(job_dir, supervisor_token):
                    return
                desired = int(_read_control(job_dir)["workers"])
                state = _counts(job_dir, len(openings))
                if (
                    not state.get("pending", 0)
                    and not state.get("running", 0)
                ):
                    return
                if slot > desired:
                    time.sleep(0.5)
                    continue
                claimed = _claim_next(job_dir, slot, len(openings))
                if claimed is None:
                    time.sleep(0.25)
                    continue
                task_id, _attempt = claimed
                opening = openings[task_id]
                position = opening_position(opening)
                setup = GameSetup(
                    "durable-{:06d}-{}".format(task_id, opening.name),
                    opening.name,
                    opening.source,
                    opening.reference,
                    opening.family,
                    "standard",
                    opening.moves,
                )
                scheduled = _ScheduledGame(
                    setup,
                    Position.from_fen(position.fen()),
                    engine,
                    engine,
                )
                # Leave a failed task claimed. The supervisor inspects the
                # dead worker's attempt count and either retries it or marks
                # it failed.
                player = (
                    external_player
                    if external_player is not None
                    else _WORKER_PLAYERS[engine]
                )
                record = play_game(
                    settings.depth,
                    settings.max_plies,
                    scheduled.position,
                    scheduled.setup,
                    player,
                    player,
                    settings.node_limit,
                    root_perturbation=settings.root_perturbation,
                )
                packet = _packet_for_record(task_id, opening, record)
                append_packet(stream, packet)
                _finish_task(job_dir, task_id)
    finally:
        if external_player is not None:
            external_player.close()


def _next_generation(job_dir: Path, slot: int) -> int:
    prefix = "worker-{:06d}-g".format(slot)
    maximum = 0
    for path in (job_dir / "shards").glob(prefix + "*.shard"):
        try:
            generation = int(path.name[len(prefix):-len(".shard")])
        except ValueError:
            continue
        maximum = max(maximum, generation)
    return maximum + 1


class _JobLock:
    def __init__(self, job_dir: Path) -> None:
        self.path = job_dir / "supervisor.lock"
        self.token = "{}-{}".format(os.getpid(), time.time_ns())

    def __enter__(self) -> "_JobLock":
        for _ in range(2):
            try:
                descriptor = os.open(
                    str(self.path),
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                )
            except FileExistsError:
                try:
                    value = json.loads(self.path.read_text(encoding="ascii"))
                    pid = int(value["pid"])
                    if not _process_exists(pid):
                        raise ProcessLookupError
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    TypeError,
                    json.JSONDecodeError,
                ):
                    self.path.unlink(missing_ok=True)
                    continue
                raise RuntimeError("another supervisor is running this job")
            os.write(
                descriptor,
                json.dumps(
                    {"pid": os.getpid(), "token": self.token},
                    separators=(",", ":"),
                ).encode("ascii"),
            )
            os.close(descriptor)
            return self
        raise RuntimeError("cannot acquire job lock")

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.path.unlink(missing_ok=True)


def _spawn_worker(
    job_dir: Path,
    slot: int,
    supervisor_token: str,
) -> multiprocessing.Process:
    generation = _next_generation(job_dir, slot)
    shard = job_dir / "shards" / "worker-{:06d}-g{:04d}.shard".format(
        slot,
        generation,
    )
    process = multiprocessing.get_context("spawn").Process(
        target=_worker_main,
        args=(str(job_dir), slot, str(shard), supervisor_token),
        name="chess-worker-{:06d}".format(slot),
    )
    process.start()
    return process


def run_job(job_dir: Path, workers: Optional[int] = None) -> dict:
    job_dir = Path(job_dir).resolve()
    job = _load_job(job_dir)
    if workers is not None:
        _write_control(job_dir, workers)
    (job_dir / "shards").mkdir(exist_ok=True)
    with _JobLock(job_dir) as lock:
        processes = {}
        try:
            # A new supervisor owns no old workers; every in-flight task is
            # reclaimed. Complete packets already written are found in shards.
            _release_claims(job_dir, 0)
            last_report = 0.0
            while True:
                for slot, process in list(processes.items()):
                    if process.is_alive():
                        continue
                    process.join()
                    _release_claims(
                        job_dir,
                        int(job["max_attempts"]),
                        slot,
                    )
                    del processes[slot]
                total = len(job["selected_openings"])
                counts = _counts(job_dir, total)
                failed = counts.get("failed", 0)
                if failed:
                    raise RuntimeError(
                        "{} task(s) failed after the retry limit".format(
                            failed
                        )
                    )
                if (
                    not counts.get("pending", 0)
                    and not counts.get("running", 0)
                ):
                    for process in processes.values():
                        process.join(timeout=10.0)
                        if process.is_alive():
                            process.terminate()
                            process.join()
                    break
                desired = int(_read_control(job_dir)["workers"])
                for slot in range(1, desired + 1):
                    if slot not in processes:
                        processes[slot] = _spawn_worker(
                            job_dir,
                            slot,
                            lock.token,
                        )
                now = time.monotonic()
                if now - last_report >= 5.0:
                    print(
                        (
                            "done={} running={} pending={} "
                            "desired_workers={} live_workers={}"
                        ).format(
                            counts.get("done", 0),
                            counts.get("running", 0),
                            counts.get("pending", 0),
                            desired,
                            len(processes),
                        ),
                        flush=True,
                    )
                    last_report = now
                time.sleep(0.5)
        finally:
            for process in processes.values():
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5.0)
        return finalize_job(job_dir)


def finalize_job(job_dir: Path) -> dict:
    job_dir = Path(job_dir)
    job = _load_job(job_dir)
    counts = _counts(job_dir, len(job["selected_openings"]))
    if counts.get("pending", 0) or counts.get("running", 0):
        raise RuntimeError("cannot finalize a job with unfinished tasks")
    if counts.get("failed", 0):
        raise RuntimeError("cannot finalize a job with failed tasks")
    packets: List[dict] = []
    shard_entries = []
    for path in sorted((job_dir / "shards").glob("*.shard")):
        contents = read_shard(path)
        packets.extend(contents.packets)
        shard_entries.append(
            {
                "path": str(path.relative_to(job_dir)).replace("\\", "/"),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "complete_packets": len(contents.packets),
                "warnings": list(contents.warnings),
            }
        )
    diagnostics = diagnose_packets(packets)
    document = build_catalog_document(job, shard_entries, diagnostics)
    write_json_atomic(job_dir / DIAGNOSTICS_NAME, diagnostics)
    write_json_atomic(job_dir / CATALOG_NAME, document)
    return diagnostics


def job_status(job_dir: Path) -> dict:
    job_dir = Path(job_dir)
    job = _load_job(job_dir)
    counts = _counts(job_dir, len(job["selected_openings"]))
    control = _read_control(job_dir) if _control_path(job_dir).exists() else {}
    return {
        "counts": counts,
        "desired_workers": control.get("workers"),
        "shards": len(list((job_dir / "shards").glob("*.shard"))),
        "complete": (job_dir / CATALOG_NAME).is_file(),
    }


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def _worker_count(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Resumable worker-shard self-play without a final merge"
        )
    )
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start")
    start.add_argument("job_dir", type=Path)
    start.add_argument("--openings-file", type=Path, required=True)
    start.add_argument(
        "--dataset-role",
        choices=DATASET_ROLES,
        required=True,
    )
    start.add_argument("--depth", type=_positive_int, default=4)
    start.add_argument("--max-plies", type=_positive_int, default=300)
    start.add_argument("--nodes-per-move", type=_positive_int)
    start.add_argument(
        "--nnue-model",
        type=Path,
        help="use this NNUE model as the evaluator for both players",
    )
    start.add_argument(
        "--external-engine",
        type=Path,
        help="use this external UCI engine for both players",
    )
    start.add_argument(
        "--external-engine-dir",
        type=Path,
        help="working directory for the external engine",
    )
    start.add_argument(
        "--external-engine-name",
        help="name recorded for the external engine in job metadata",
    )
    start.add_argument(
        "--external-hash-mb",
        type=_positive_int,
        help="hash size in MiB for each external engine process (default 16)",
    )
    start.add_argument(
        "--external-threads",
        type=_positive_int,
        help="search threads for each external engine process (default 1)",
    )
    start.add_argument(
        "--root-perturbation",
        action="store_true",
        help="enable bounded root-move perturbation for generated games",
    )
    start.add_argument(
        "--root-perturbation-seed",
        type=int,
        default=DEFAULT_ROOT_PERTURBATION_SEED,
    )
    start.add_argument(
        "--root-perturbation-margin-cp",
        type=int,
        default=ROOT_PERTURBATION_MARGIN_CP,
    )
    start.add_argument(
        "--root-perturbation-candidates",
        type=int,
        default=ROOT_PERTURBATION_CANDIDATES,
    )
    start.add_argument("--workers", type=_worker_count, default=40)
    resume = commands.add_parser("resume")
    resume.add_argument("job_dir", type=Path)
    resume.add_argument("--workers", type=_worker_count)
    change = commands.add_parser("set-workers")
    change.add_argument("job_dir", type=Path)
    change.add_argument("workers", type=_worker_count)
    status = commands.add_parser("status")
    status.add_argument("job_dir", type=Path)
    finalize = commands.add_parser("finalize")
    finalize.add_argument("job_dir", type=Path)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "start":
        root_perturbation = RootPerturbationConfig(
            enabled=args.root_perturbation,
            seed=args.root_perturbation_seed,
            score_margin_cp=args.root_perturbation_margin_cp,
            candidate_limit=args.root_perturbation_candidates,
        )
        root_perturbation.validate()
        external_engine = None
        if args.external_engine is not None:
            external_engine = ExternalEngineConfig(
                args.external_engine,
                args.external_engine_dir,
                args.external_engine_name,
                args.external_hash_mb or 16,
                args.external_threads or 1,
            )
        elif any(
            value is not None
            for value in (
                args.external_engine_dir,
                args.external_engine_name,
                args.external_hash_mb,
                args.external_threads,
            )
        ):
            raise ValueError(
                "external engine options require --external-engine"
            )
        initialize_job(
            args.job_dir,
            args.openings_file,
            args.dataset_role,
            args.depth,
            args.max_plies,
            args.nodes_per_move,
            args.workers,
            root_perturbation,
            args.nnue_model,
            external_engine=external_engine,
        )
        result = run_job(args.job_dir)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    elif args.command == "resume":
        result = run_job(args.job_dir, args.workers)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    elif args.command == "set-workers":
        set_worker_count(args.job_dir, args.workers)
        print("workers={}".format(args.workers))
    elif args.command == "status":
        print(
            json.dumps(
                job_status(args.job_dir),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
    else:
        result = finalize_job(args.job_dir)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
