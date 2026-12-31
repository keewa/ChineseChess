from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional


BASE = Path(
    os.environ.get("CHINESE_CHESS_BASE")
    or Path(__file__).resolve().parents[3]
)
sys.path.insert(0, str(BASE))

from chinese_chess.nnue.model import NNUEModel, save_model
from chinese_chess.nnue.training import load_checkpoint
PYTHON = os.environ.get("CHINESE_CHESS_PYTHON") or sys.executable
EXP = BASE / "local/runs/pipelines/20261228-resume"
LOGS = EXP / "logs"
PIDS = EXP / "pids"
MODELS = EXP / "models"
TRAINING = BASE / "local/runs/training"
MATCHES = BASE / "local/runs/matches"
OPENINGS = BASE / "local/data/openings"
CANDIDATES = BASE / "local/models/candidates"

CANDIDATE_21 = CANDIDATES / "21-d4-traj3-s2026-e2/best.npz"
CANDIDATE_22 = CANDIDATES / "22-d4-all6-s2026-e2/best.npz"
CHAMPION = CANDIDATE_22
CHAMPION_SHA256 = (
    "a0246fc6ef8638ae2788b58d716f6f1d89d51c88e3af1fff41e2320e48812f4e"
)
CANDIDATE_20 = CANDIDATES / "20-d4-traj1-s2026/best.npz"
CANDIDATE_19 = CANDIDATES / "19-clean-relation/best.npz"
E1_REPRO = (
    TRAINING
    / "20261225-d4-traj3-s2026-e1-repro/best.npz"
)

OLD_D4 = (
    TRAINING
    / "20261221-d4-full-outcome-only-view/train-outcome-only.bin"
)
D4_TRAJ1 = (
    TRAINING / "20261224-d4-traj1-outcome-only/train-outcome-only.bin"
)
D4_TRAJ2 = (
    TRAINING / "20261225-d4-traj2-outcome-only/train-outcome-only.bin"
)
D4_TRAJ3 = (
    TRAINING / "20261225-d4-traj3-outcome-only/train-outcome-only.bin"
)
D4_TRAJ4 = (
    TRAINING / "20261225-d4-traj4-outcome-only/train-outcome-only.bin"
)
D8_TRAJ1 = (
    TRAINING / "20261224-d8-views/full-13113-outcome-only.bin"
)
VALIDATION = (
    BASE
    / "local/data/datasets/d4-complete-v1/validation-700/dataset.catalog.json"
)
TRAIN_OPENINGS = BASE / "local/data/openings/train-all-13113.json"
POOL_SCREEN = OPENINGS / "fresh-synthetic-100-89.json"
POOL_D8 = OPENINGS / "fresh-synthetic-50-90.json"
POOL_CONFIRM = OPENINGS / "fresh-synthetic-200-91.json"
TEACHER_PILOT_OPENINGS = (
    OPENINGS / "champion22-teacher-pilot-2048.json"
)
TEACHER_PILOT_VIEW = (
    TRAINING
    / "20261230-d4-c22-teacher-pilot-outcome-only/train-outcome-only.bin"
)
TEACHER_FULL_VIEW = (
    TRAINING
    / "20261230-d4-c22-teacher-full-outcome-only/train-outcome-only.bin"
)
D6_TEACHER_PILOT_VIEW = (
    TRAINING
    / "20261230-d6-c22-teacher-pilot-outcome-only/train-outcome-only.bin"
)

MAX_CORES = 150
MAX_ACTIVE_TRAINING = 12


def timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    line = "{} {}".format(timestamp(), message)
    print(line, flush=True)
    with (EXP / "orchestrator.log").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def environment() -> dict[str, str]:
    result = os.environ.copy()
    result.update(
        {
            "PYTHONPATH": str(BASE),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "CHINESE_CHESS_SEARCH_BACKEND": "native",
        }
    )
    return result


def process_alive(pid: int) -> bool:
    stat_path = Path("/proc/{}/stat".format(pid))
    try:
        fields = stat_path.read_text(encoding="ascii").split()
        if len(fields) > 2 and fields[2] == "Z":
            return False
    except OSError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_pid(path: Path) -> Optional[int]:
    try:
        return int(path.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return None


def pid_alive(path: Path) -> bool:
    pid = read_pid(path)
    return bool(pid and process_alive(pid))


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def start_process(
    key: str,
    command: list[str],
    initial_workers: Optional[int] = None,
) -> int:
    pid_path = PIDS / (key + ".pid")
    if pid_alive(pid_path):
        return read_pid(pid_path) or 0
    log_path = LOGS / (key + ".log")
    with log_path.open("ab") as stream:
        process = subprocess.Popen(
            command,
            cwd=str(BASE),
            env=environment(),
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pid_path.write_text(str(process.pid), encoding="ascii")
    if initial_workers is not None:
        log("START {} pid={} workers={}".format(key, process.pid, initial_workers))
    else:
        log("START {} pid={}".format(key, process.pid))
    return process.pid


def read_match_summary(job_dir: Path) -> Optional[dict]:
    path = job_dir / "result.catalog.json"
    if not path.is_file():
        return None
    document = json.loads(path.read_text(encoding="utf-8"))
    summary = document["summary"]
    a = summary["A"]
    games = int(summary.get("completed_games", a.get("games", 0)))
    wins = int(a["wins"])
    draws = int(a["draws"])
    losses = int(a["losses"])
    unresolved = int(a["unresolved"])
    decided = wins + draws + losses
    return {
        "games": games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "unresolved": unresolved,
        "score_rate_excluding_unresolved": (
            (wins + 0.5 * draws) / decided if decided else None
        ),
        "score_rate_unresolved_half": (
            (wins + 0.5 * draws + 0.5 * unresolved) / games
            if games
            else None
        ),
    }


def initialized_training_jobs() -> list[dict]:
    jobs = [
        {
            "key": "d4all5-s2026",
            "name": "20261228-d4-all5-s2026",
            "seed": 2026,
            "data": [OLD_D4, D4_TRAJ1, D4_TRAJ2, D4_TRAJ3, D4_TRAJ4],
        },
        {
            "key": "d4all5-s2027",
            "name": "20261228-d4-all5-s2027",
            "seed": 2027,
            "data": [OLD_D4, D4_TRAJ1, D4_TRAJ2, D4_TRAJ3, D4_TRAJ4],
        },
        {
            "key": "d4all5-s2028",
            "name": "20261228-d4-all5-s2028",
            "seed": 2028,
            "data": [OLD_D4, D4_TRAJ1, D4_TRAJ2, D4_TRAJ3, D4_TRAJ4],
        },
        {
            "key": "d8first-s2026",
            "name": "20261228-old4-d8first-s2026",
            "seed": 2026,
            "data": [OLD_D4, D8_TRAJ1],
        },
        {
            "key": "d8first-s2027",
            "name": "20261228-old4-d8first-s2027",
            "seed": 2027,
            "data": [OLD_D4, D8_TRAJ1],
        },
    ]
    d4_traj5 = (
        TRAINING
        / "20261228-d4-traj5-outcome-only/train-outcome-only.bin"
    )
    if d4_traj5.is_file():
        for seed in (2026, 2027):
            jobs.append(
                {
                    "key": "d4all6-s{}".format(seed),
                    "name": "20261228-d4-all6-s{}".format(seed),
                    "seed": seed,
                    "data": [
                        OLD_D4,
                        D4_TRAJ1,
                        D4_TRAJ2,
                        D4_TRAJ3,
                        D4_TRAJ4,
                        d4_traj5,
                    ],
                }
            )
    d8_traj2 = (
        TRAINING
        / "20261228-d8-traj2-outcome-only/train-outcome-only.bin"
    )
    if d8_traj2.is_file():
        for seed in (2026, 2027):
            jobs.append(
                {
                    "key": "d8both-s{}".format(seed),
                    "name": "20261228-old4-d8both-s{}".format(seed),
                    "seed": seed,
                    "data": [OLD_D4, D8_TRAJ1, d8_traj2],
                }
            )
    d4_traj6 = (
        TRAINING
        / "20261228-d4-traj6-outcome-only/train-outcome-only.bin"
    )
    if d4_traj6.is_file():
        for seed in (2026, 2027):
            jobs.append(
                {
                    "key": "d4all7-s{}".format(seed),
                    "name": "20261228-d4-all7-s{}".format(seed),
                    "seed": seed,
                    "data": [
                        OLD_D4,
                        D4_TRAJ1,
                        D4_TRAJ2,
                        D4_TRAJ3,
                        D4_TRAJ4,
                        d4_traj5,
                        d4_traj6,
                    ],
                }
            )
    d4_traj7 = (
        TRAINING
        / "20261228-d4-traj7-outcome-only/train-outcome-only.bin"
    )
    if d4_traj7.is_file():
        for seed in (2026, 2027):
            jobs.append(
                {
                    "key": "d4all8-s{}".format(seed),
                    "name": "20261228-d4-all8-s{}".format(seed),
                    "seed": seed,
                    "data": [
                        OLD_D4,
                        D4_TRAJ1,
                        D4_TRAJ2,
                        D4_TRAJ3,
                        D4_TRAJ4,
                        d4_traj5,
                        d4_traj6,
                        d4_traj7,
                    ],
                }
            )
    d4_traj8 = (
        TRAINING
        / "20261228-d4-traj8-outcome-only/train-outcome-only.bin"
    )
    if d4_traj8.is_file():
        for key, seed, initial in (
            ("d4all9-c21-s2026", 2026, CANDIDATE_21),
            ("d4all9-c22-s2026", 2026, CANDIDATE_22),
            ("d4all9-c22-s2027", 2027, CANDIDATE_22),
        ):
            jobs.append(
                {
                    "key": key,
                    "name": "20261228-" + key,
                    "seed": seed,
                    "initial_model": initial,
                    "data": [
                        OLD_D4,
                        D4_TRAJ1,
                        D4_TRAJ2,
                        D4_TRAJ3,
                        D4_TRAJ4,
                        d4_traj5,
                        d4_traj6,
                        d4_traj7,
                        d4_traj8,
                    ],
                }
            )
    d4_traj9 = (
        TRAINING
        / "20261228-d4-traj9-outcome-only/train-outcome-only.bin"
    )
    if d4_traj9.is_file():
        for key, seed, initial in (
            ("d4all10-c21-s2026", 2026, CANDIDATE_21),
            ("d4all10-c22-s2026", 2026, CANDIDATE_22),
            ("d4all10-c22-s2027", 2027, CANDIDATE_22),
        ):
            jobs.append(
                {
                    "key": key,
                    "name": "20261228-" + key,
                    "seed": seed,
                    "initial_model": initial,
                    "data": [
                        OLD_D4,
                        D4_TRAJ1,
                        D4_TRAJ2,
                        D4_TRAJ3,
                        D4_TRAJ4,
                        d4_traj5,
                        d4_traj6,
                        d4_traj7,
                        d4_traj8,
                        d4_traj9,
                    ],
                }
            )
    d4_traj10 = (
        TRAINING
        / "20261228-d4-traj10-outcome-only/train-outcome-only.bin"
    )
    if d4_traj10.is_file():
        for key, initial in (
            ("d4all11-c21-s2026", CANDIDATE_21),
            ("d4all11-c22-s2026", CANDIDATE_22),
        ):
            jobs.append(
                {
                    "key": key,
                    "name": "20261228-" + key,
                    "seed": 2026,
                    "initial_model": initial,
                    "data": [
                        OLD_D4,
                        D4_TRAJ1,
                        D4_TRAJ2,
                        D4_TRAJ3,
                        D4_TRAJ4,
                        d4_traj5,
                        d4_traj6,
                        d4_traj7,
                        d4_traj8,
                        d4_traj9,
                        d4_traj10,
                    ],
                }
            )
    d4_traj11 = (
        TRAINING
        / "20261228-d4-traj11-outcome-only/train-outcome-only.bin"
    )
    if d4_traj11.is_file():
        for key, initial in (
            ("d4all12-c21-s2026", CANDIDATE_21),
            ("d4all12-c22-s2026", CANDIDATE_22),
        ):
            jobs.append(
                {
                    "key": key,
                    "name": "20261228-" + key,
                    "seed": 2026,
                    "initial_model": initial,
                    "data": [
                        OLD_D4,
                        D4_TRAJ1,
                        D4_TRAJ2,
                        D4_TRAJ3,
                        D4_TRAJ4,
                        d4_traj5,
                        d4_traj6,
                        d4_traj7,
                        d4_traj8,
                        d4_traj9,
                        d4_traj10,
                        d4_traj11,
                    ],
                }
            )
    d4_traj12 = (
        TRAINING
        / "20261228-d4-traj12-outcome-only/train-outcome-only.bin"
    )
    if d4_traj12.is_file():
        for key, initial in (
            ("d4all13-c21-s2026", CANDIDATE_21),
            ("d4all13-c22-s2026", CANDIDATE_22),
        ):
            jobs.append(
                {
                    "key": key,
                    "name": "20261228-" + key,
                    "seed": 2026,
                    "initial_model": initial,
                    "data": [
                        OLD_D4,
                        D4_TRAJ1,
                        D4_TRAJ2,
                        D4_TRAJ3,
                        D4_TRAJ4,
                        d4_traj5,
                        d4_traj6,
                        d4_traj7,
                        d4_traj8,
                        d4_traj9,
                        d4_traj10,
                        d4_traj11,
                        d4_traj12,
                    ],
                }
            )
    for trajectory in range(13, 17):
        view = (
            TRAINING
            / "20261228-d4-traj{}-outcome-only/train-outcome-only.bin".format(
                trajectory
            )
        )
        if not view.is_file():
            continue
        data = [
            OLD_D4,
            D4_TRAJ1,
            D4_TRAJ2,
            D4_TRAJ3,
            D4_TRAJ4,
        ]
        data.extend(
            TRAINING
            / "20261228-d4-traj{}-outcome-only/train-outcome-only.bin".format(
                index
            )
            for index in range(5, trajectory + 1)
        )
        for suffix, seed, initial in (
            ("c22-s2026", 2026, CANDIDATE_22),
            ("c22-s2027", 2027, CANDIDATE_22),
        ):
            key = "d4all{}-{}".format(trajectory + 1, suffix)
            jobs.append(
                {
                    "key": key,
                    "name": "20261228-" + key,
                    "seed": seed,
                    "initial_model": initial,
                    "data": data,
                }
            )
    if TEACHER_PILOT_VIEW.is_file():
        for seed in (2026, 2027):
            jobs.append(
                {
                    "key": "teacher22-d4-pilot-s{}".format(seed),
                    "name": "20261230-teacher22-d4-pilot-s{}".format(seed),
                    "seed": seed,
                    "initial_model": CANDIDATE_22,
                    "data": [OLD_D4, TEACHER_PILOT_VIEW],
                }
            )
    if TEACHER_FULL_VIEW.is_file():
        data = [
            OLD_D4,
            D4_TRAJ1,
            D4_TRAJ2,
            D4_TRAJ3,
            D4_TRAJ4,
        ]
        data.extend(
            TRAINING
            / "20261228-d4-traj{}-outcome-only/train-outcome-only.bin".format(
                index
            )
            for index in range(5, 17)
        )
        data.append(TEACHER_FULL_VIEW)
        for seed in (2026, 2027):
            jobs.append(
                {
                    "key": "teacher22-d4-full-s{}".format(seed),
                    "name": "20261230-teacher22-d4-full-s{}".format(seed),
                    "seed": seed,
                    "initial_model": CANDIDATE_22,
                    "data": data,
                }
            )
    if D6_TEACHER_PILOT_VIEW.is_file():
        for seed in (2026, 2027):
            jobs.append(
                {
                    "key": "teacher22-d6-pilot-s{}".format(seed),
                    "name": "20261230-teacher22-d6-pilot-s{}".format(seed),
                    "seed": seed,
                    "initial_model": CANDIDATE_22,
                    "data": [OLD_D4, D6_TEACHER_PILOT_VIEW],
                }
            )
    return jobs


def training_dir(job: dict) -> Path:
    return TRAINING / job["name"]


def launch_training_job(job: dict) -> None:
    run_dir = training_dir(job)
    pid_path = PIDS / ("train-" + job["key"] + ".pid")
    if (run_dir / "final.npz").is_file():
        return
    if pid_alive(pid_path):
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [PYTHON, "-u", "-m", "chinese_chess", "nnue-train"]
    for path in job["data"]:
        command.extend(["--data", str(path)])
    command.extend(
        [
            "--validation-data",
            str(VALIDATION),
            "--initial-model",
            str(job.get("initial_model", CANDIDATE_21)),
            "--checkpoint",
            str(run_dir / "checkpoint.npz"),
            "--output",
            str(run_dir / "final.npz"),
            "--best-output",
            str(run_dir / "best.npz"),
            "--epochs",
            "20",
            "--batch-size",
            "32",
            "--learning-rate",
            "0.0001",
            "--seed",
            str(job["seed"]),
            "--save-every",
            "1",
            "--patience",
            "3",
            "--outcome-loss-weight",
            "1.0",
            "--draw-loss-weight",
            "0.0",
            "--score-loss-weight",
            "0.5",
        ]
    )
    start_process("train-" + job["key"], command)


def capture_epoch_models(training_jobs: list[dict]) -> None:
    for job in training_jobs:
        checkpoint_path = training_dir(job) / "checkpoint.npz"
        if not checkpoint_path.is_file():
            continue
        try:
            loaded = load_checkpoint(checkpoint_path)
        except (OSError, ValueError, KeyError):
            continue
        epoch = int(loaded.session.completed_epoch)
        if epoch < 1:
            continue
        output = MODELS / "{}-e{}.npz".format(job["key"], epoch)
        if not output.is_file():
            model = NNUEModel(
                **loaded.session.model.parameters(),
                feature_version=loaded.session.model.feature_version,
                relation_features=loaded.session.model.relation_features,
            )
            temporary = output.with_name("." + output.name + ".tmp.npz")
            save_model(temporary, model)
            os.replace(temporary, output)
            log("SNAPSHOT {} epoch={} -> {}".format(job["key"], epoch, output))
        best_epoch = loaded.session.best_epoch
        best_parameters = loaded.session.best_model_parameters
        if (
            best_epoch is not None
            and best_parameters is not None
            and int(best_epoch) != epoch
        ):
            best_output = MODELS / "{}-best-e{}.npz".format(
                job["key"],
                int(best_epoch),
            )
            if not best_output.is_file():
                best_model = NNUEModel(
                    **best_parameters,
                    feature_version=loaded.session.model.feature_version,
                    relation_features=loaded.session.model.relation_features,
                )
                best_temporary = best_output.with_name(
                    "." + best_output.name + ".tmp.npz"
                )
                save_model(best_temporary, best_model)
                os.replace(best_temporary, best_output)
                log(
                    "SNAPSHOT {} best_epoch={} -> {}".format(
                        job["key"],
                        int(best_epoch),
                        best_output,
                    )
                )


def generation_steps() -> list[dict]:
    steps = [
        {
            "key": "gen-d4-traj5",
            "job_dir": TRAINING / "20261228-d4-traj5-s202612281",
            "kind": "new",
            "depth": 4,
            "seed": 202612281,
            "view_dir": TRAINING / "20261228-d4-traj5-outcome-only",
        },
        {
            "key": "gen-d8-traj2",
            "job_dir": TRAINING / "20261225-d8-traj2-s202612242",
            "kind": "resume",
            "depth": 8,
            "seed": 202612242,
            "view_dir": TRAINING / "20261228-d8-traj2-outcome-only",
        },
        {
            "key": "gen-d4-traj6",
            "job_dir": TRAINING / "20261228-d4-traj6-s202612282",
            "kind": "new",
            "depth": 4,
            "seed": 202612282,
            "view_dir": TRAINING / "20261228-d4-traj6-outcome-only",
        },
        {
            "key": "gen-d8-traj3",
            "job_dir": TRAINING / "20261228-d8-traj3-s202612283",
            "kind": "new",
            "depth": 8,
            "seed": 202612283,
            "view_dir": TRAINING / "20261228-d8-traj3-outcome-only",
            "paused": True,
        },
        {
            "key": "gen-d4-traj7",
            "job_dir": TRAINING / "20261228-d4-traj7-s202612284",
            "kind": "new",
            "depth": 4,
            "seed": 202612284,
            "view_dir": TRAINING / "20261228-d4-traj7-outcome-only",
        },
        {
            "key": "gen-d4-traj8",
            "job_dir": TRAINING / "20261228-d4-traj8-s202612285",
            "kind": "new",
            "depth": 4,
            "seed": 202612285,
            "view_dir": TRAINING / "20261228-d4-traj8-outcome-only",
        },
        {
            "key": "gen-d4-traj9",
            "job_dir": TRAINING / "20261228-d4-traj9-s202612286",
            "kind": "new",
            "depth": 4,
            "seed": 202612286,
            "view_dir": TRAINING / "20261228-d4-traj9-outcome-only",
        },
        {
            "key": "gen-d4-traj10",
            "job_dir": TRAINING / "20261228-d4-traj10-s202612287",
            "kind": "new",
            "depth": 4,
            "seed": 202612287,
            "view_dir": TRAINING / "20261228-d4-traj10-outcome-only",
        },
        {
            "key": "gen-d4-traj11",
            "job_dir": TRAINING / "20261228-d4-traj11-s202612288",
            "kind": "new",
            "depth": 4,
            "seed": 202612288,
            "view_dir": TRAINING / "20261228-d4-traj11-outcome-only",
        },
        {
            "key": "gen-d4-traj12",
            "job_dir": TRAINING / "20261228-d4-traj12-s202612289",
            "kind": "new",
            "depth": 4,
            "seed": 202612289,
            "view_dir": TRAINING / "20261228-d4-traj12-outcome-only",
        },
    ]
    for trajectory in range(13, 17):
        seed = 202612277 + trajectory
        steps.append(
            {
                "key": "gen-d4-traj{}".format(trajectory),
                "job_dir": TRAINING
                / "20261228-d4-traj{}-s{}".format(trajectory, seed),
                "kind": "new",
                "depth": 4,
                "seed": seed,
                "view_dir": TRAINING
                / "20261228-d4-traj{}-outcome-only".format(trajectory),
            }
        )
    steps.extend(
        [
            {
                "key": "gen-d4-c22-teacher-pilot",
                "job_dir": TRAINING
                / "20261230-d4-c22-teacher-pilot-s202612301",
                "kind": "new",
                "depth": 4,
                "seed": 202612301,
                "openings_file": TEACHER_PILOT_OPENINGS,
                "nnue_model": CANDIDATE_22,
                "view_dir": TEACHER_PILOT_VIEW.parent,
            },
            {
                "key": "gen-d4-c22-teacher-full",
                "job_dir": TRAINING
                / "20261230-d4-c22-teacher-full-s202612302",
                "kind": "new",
                "depth": 4,
                "seed": 202612302,
                "nnue_model": CANDIDATE_22,
                "view_dir": TEACHER_FULL_VIEW.parent,
                "gate_manifest": str(TEACHER_PILOT_VIEW) + ".manifest.json",
            },
            {
                "key": "gen-d6-c22-teacher-pilot",
                "job_dir": TRAINING
                / "20261230-d6-c22-teacher-pilot-s202612303",
                "kind": "new",
                "depth": 6,
                "seed": 202612303,
                "openings_file": TEACHER_PILOT_OPENINGS,
                "nnue_model": CANDIDATE_22,
                "view_dir": D6_TEACHER_PILOT_VIEW.parent,
                "gate_manifest": str(TEACHER_PILOT_VIEW) + ".manifest.json",
            },
        ]
    )
    return steps


def generation_counts(step: dict) -> Optional[dict]:
    job_dir = step["job_dir"]
    job_path = job_dir / "job.json"
    if not job_path.is_file():
        return None
    job = json.loads(job_path.read_text(encoding="utf-8"))
    total = len(job["selected_openings"])
    count = lambda name: len(list((job_dir / "state" / name).glob("task-*")))
    done = count("done")
    failed = count("failed")
    running = len(list((job_dir / "state" / "claims").glob("*.claim")))
    return {
        "total": total,
        "done": done,
        "failed": failed,
        "running": running,
        "pending": max(0, total - done - failed - running),
        "complete": done == total and failed == 0,
    }


def view_path(step: dict) -> Path:
    return step["view_dir"] / "train-outcome-only.bin"


def generation_gate_open(step: dict) -> bool:
    manifest_path = step.get("gate_manifest")
    if not manifest_path:
        return True
    path = Path(manifest_path)
    if not path.is_file():
        return False
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        int(manifest.get("snapshot_games", 0)) >= 2048
        and int(manifest.get("samples", 0)) >= 20000
        and manifest.get("source_nnue_model_sha256") == CHAMPION_SHA256
    )


def launch_generation(step: dict, workers: int) -> None:
    pid_path = PIDS / (step["key"] + ".pid")
    if pid_alive(pid_path):
        return
    counts = generation_counts(step)
    if counts is not None and counts["complete"]:
        return
    if step["kind"] == "resume" or counts is not None:
        command = [
            PYTHON,
            "-u",
            "-m",
            "chinese_chess",
            "resumable-selfplay",
            "resume",
            str(step["job_dir"]),
            "--workers",
            str(workers),
        ]
    else:
        command = [
            PYTHON,
            "-u",
            "-m",
            "chinese_chess",
            "resumable-selfplay",
            "start",
            str(step["job_dir"]),
            "--openings-file",
            str(step.get("openings_file", TRAIN_OPENINGS)),
            "--dataset-role",
            "train",
            "--depth",
            str(step["depth"]),
            "--max-plies",
            "300",
            "--root-perturbation",
            "--root-perturbation-seed",
            str(step["seed"]),
            "--workers",
            str(workers),
        ]
        if step.get("nnue_model"):
            command.extend(
                ["--nnue-model", str(step["nnue_model"])]
            )
    start_process(step["key"], command, workers)


def update_generation_workers(step: dict, workers: int) -> None:
    counts = generation_counts(step)
    if counts is None:
        return
    job_dir = step["job_dir"]
    control_path = job_dir / "control.json"
    current = 0
    if control_path.is_file():
        current = int(
            json.loads(control_path.read_text(encoding="utf-8")).get(
                "workers", 0
            )
        )
    bounded = max(0, min(workers, counts["pending"] + counts["running"]))
    if bounded == current:
        return
    subprocess.run(
        [
            PYTHON,
            "-m",
            "chinese_chess",
            "server-jobs",
            "set-workers",
            str(job_dir),
            str(bounded),
        ],
        cwd=str(BASE),
        env=environment(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    log("WORKERS {} {} -> {}".format(step["key"], current, bounded))


def derive_view(step: dict, reference_bin: Path) -> bool:
    output = view_path(step)
    if output.is_file():
        return True
    counts = generation_counts(step)
    if counts is None or not counts["complete"]:
        return False
    step["view_dir"].mkdir(parents=True, exist_ok=True)
    log("DERIVE {} -> {}".format(step["key"], output))
    with (LOGS / ("derive-" + step["key"] + ".log")).open("ab") as stream:
        subprocess.run(
            [
                PYTHON,
                "-u",
                "-m",
                "chinese_chess",
                "outcome-view",
                "--job-dir",
                str(step["job_dir"]),
                "--output",
                str(output),
                "--dataset-role",
                "train",
                "--compare-bin",
                str(reference_bin),
            ],
            cwd=str(BASE),
            env=environment(),
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return output.is_file()


def match_specs(
    training_jobs: list[dict],
) -> list[dict]:
    specs = [
        {
            "key": "d8-c21-vs-c20-v90",
            "job_dir": MATCHES / "20261228-d8-c21-vs-c20-v90-100",
            "pool": POOL_D8,
            "depth": 8,
            "workers": 20,
            "a_name": "candidate21",
            "a_model": CANDIDATE_21,
            "b_name": "candidate20",
            "b_model": CANDIDATE_20,
            "freeze": False,
        },
        {
            "key": "d8-c20-vs-c19-v90",
            "job_dir": MATCHES / "20261228-d8-c20-vs-c19-v90-100",
            "pool": POOL_D8,
            "depth": 8,
            "workers": 20,
            "a_name": "candidate20",
            "a_model": CANDIDATE_20,
            "b_name": "candidate19",
            "b_model": CANDIDATE_19,
            "freeze": False,
        },
        {
            "key": "e1-repro-vs-c21-v89",
            "job_dir": MATCHES / "20261228-e1-repro-vs-c21-v89-200",
            "pool": POOL_SCREEN,
            "depth": 4,
            "workers": 20,
            "a_name": "e1-repro",
            "a_model": E1_REPRO,
            "b_name": "candidate21",
            "b_model": CANDIDATE_21,
            "freeze": False,
        },
    ]
    e1_screen_dir = MATCHES / "20261228-e1-repro-vs-c21-v89-200"
    e1_screen = read_match_summary(e1_screen_dir)
    if (
        e1_screen is not None
        and e1_screen["score_rate_excluding_unresolved"] is not None
        and e1_screen["score_rate_excluding_unresolved"] > 0.5
    ):
        specs.append(
            {
                "key": "confirm-e1-repro",
                "job_dir": MATCHES / "20261228-e1-repro-confirm-v91-400",
                "pool": POOL_CONFIRM,
                "depth": 4,
                "workers": 20,
                "a_name": "e1-repro",
                "a_model": E1_REPRO,
                "b_name": "candidate21",
                "b_model": CANDIDATE_21,
                "freeze": False,
            }
        )
    d4all6_e2_model = MODELS / "d4all6-s2026-e2.npz"
    if d4all6_e2_model.is_file():
        specs.append(
            {
                "key": "headtohead-e1-vs-d4all6e2",
                "job_dir": (
                    MATCHES
                    / "20261228-headtohead-e1-vs-d4all6e2-v91-400"
                ),
                "pool": POOL_CONFIRM,
                "depth": 4,
                "workers": 20,
                "a_name": "e1-repro",
                "a_model": E1_REPRO,
                "b_name": "d4all6-s2026-e2",
                "b_model": d4all6_e2_model,
                "freeze": False,
            }
        )
    d4all5_e4_model = MODELS / "d4all5-s2027-e4.npz"
    if CANDIDATE_22.is_file() and d4all5_e4_model.is_file():
        specs.append(
            {
                "key": "headtohead-c22-vs-d4all5e4",
                "job_dir": (
                    MATCHES
                    / "20261228-headtohead-c22-vs-d4all5e4-v91-400"
                ),
                "pool": POOL_CONFIRM,
                "depth": 4,
                "workers": 20,
                "a_name": "candidate22",
                "a_model": CANDIDATE_22,
                "b_name": "d4all5-s2027-e4",
                "b_model": d4all5_e4_model,
                "freeze": False,
            }
        )
    d4all7_e1_model = MODELS / "d4all7-s2026-e1.npz"
    if CANDIDATE_22.is_file() and d4all7_e1_model.is_file():
        specs.append(
            {
                "key": "headtohead-c22-vs-d4all7e1",
                "job_dir": (
                    MATCHES
                    / "20261228-headtohead-c22-vs-d4all7e1-v91-400"
                ),
                "pool": POOL_CONFIRM,
                "depth": 4,
                "workers": 20,
                "a_name": "candidate22",
                "a_model": CANDIDATE_22,
                "b_name": "d4all7-s2026-e1",
                "b_model": d4all7_e1_model,
                "freeze": False,
            }
        )
    d4all8_e1_model = MODELS / "d4all8-s2026-e1.npz"
    if CANDIDATE_22.is_file() and d4all8_e1_model.is_file():
        specs.append(
            {
                "key": "headtohead-c22-vs-d4all8e1",
                "job_dir": (
                    MATCHES
                    / "20261228-headtohead-c22-vs-d4all8e1-v91-400"
                ),
                "pool": POOL_CONFIRM,
                "depth": 4,
                "workers": 20,
                "a_name": "candidate22",
                "a_model": CANDIDATE_22,
                "b_name": "d4all8-s2026-e1",
                "b_model": d4all8_e1_model,
                "freeze": False,
            }
        )
    for job in training_jobs:
        run_dir = training_dir(job)
        final = run_dir / "final.npz"
        best = run_dir / "best.npz"
        if job["key"].startswith(("d8first", "d8both")):
            continue
        if final.is_file() and best.is_file():
            snapshot = MODELS / (job["key"] + ".npz")
            if not snapshot.is_file():
                MODELS.mkdir(parents=True, exist_ok=True)
                shutil.copy2(best, snapshot)
                log("COPY_MODEL {} -> {}".format(best, snapshot))
            screen_dir = MATCHES / (
                "20261228-screen-{}-v89".format(job["key"])
            )
            specs.append(
                {
                    "key": "screen-" + job["key"],
                    "job_dir": screen_dir,
                    "pool": POOL_SCREEN,
                    "depth": 4,
                    "workers": 20,
                    "a_name": job["key"],
                    "a_model": snapshot,
                    "b_name": "candidate22",
                    "b_model": CHAMPION,
                    "freeze": False,
                }
            )
            screen = read_match_summary(screen_dir)
            if (
                screen is not None
                and screen["score_rate_excluding_unresolved"] is not None
                and screen["score_rate_excluding_unresolved"] > 0.5
            ):
                confirm_dir = MATCHES / (
                    "20261228-confirm-{}-v91".format(job["key"])
                )
                specs.append(
                    {
                        "key": "confirm-" + job["key"],
                        "job_dir": confirm_dir,
                        "pool": POOL_CONFIRM,
                        "depth": 4,
                        "workers": 20,
                        "a_name": job["key"],
                        "a_model": snapshot,
                        "b_name": "candidate22",
                        "b_model": CHAMPION,
                        "freeze": False,
                    }
                )
        epoch_models = sorted(
            set(MODELS.glob(job["key"] + "-e*.npz"))
            | set(MODELS.glob(job["key"] + "-best-e*.npz"))
        )
        for model_path in epoch_models:
            stem = model_path.stem
            epoch_label = stem.removeprefix(job["key"] + "-")
            epoch_dir = MATCHES / (
                "20261228-epoch-{}-{}-v89".format(
                    job["key"],
                    epoch_label,
                )
            )
            specs.append(
                {
                    "key": "epoch-{}-{}".format(job["key"], epoch_label),
                    "job_dir": epoch_dir,
                    "pool": POOL_SCREEN,
                    "depth": 4,
                    "workers": 20,
                    "a_name": "{}-{}".format(job["key"], epoch_label),
                    "a_model": model_path,
                    "b_name": "candidate22",
                    "b_model": CHAMPION,
                    "freeze": False,
                }
            )
            epoch_screen = read_match_summary(epoch_dir)
            if (
                epoch_screen is not None
                and epoch_screen["score_rate_excluding_unresolved"] is not None
                and epoch_screen["score_rate_excluding_unresolved"] > 0.5
            ):
                confirm_dir = MATCHES / (
                    "20261228-epoch-confirm-{}-{}-v91".format(
                        job["key"],
                        epoch_label,
                    )
                )
                specs.append(
                    {
                        "key": "epoch-confirm-{}-{}".format(
                            job["key"],
                            epoch_label,
                        ),
                        "job_dir": confirm_dir,
                        "pool": POOL_CONFIRM,
                        "depth": 4,
                        "workers": 20,
                        "a_name": "{}-{}".format(
                            job["key"],
                            epoch_label,
                        ),
                        "a_model": model_path,
                        "b_name": "candidate22",
                        "b_model": CHAMPION,
                        "freeze": False,
                    }
                )
    return specs


def launch_match(spec: dict) -> None:
    job_dir = spec["job_dir"]
    if read_match_summary(job_dir) is not None:
        return
    pid_path = PIDS / ("match-" + spec["key"] + ".pid")
    if pid_alive(pid_path):
        return
    if not spec["pool"].is_file() or not spec["a_model"].is_file() or not spec["b_model"].is_file():
        return
    command = [
        PYTHON,
        "-u",
        "-m",
        "chinese_chess",
        "server-jobs",
        "comparison",
        str(job_dir),
        "--openings-file",
        str(spec["pool"]),
        "--depth",
        str(spec["depth"]),
        "--max-plies",
        "300",
        "--workers",
        str(spec["workers"]),
        "--a-name",
        spec["a_name"],
        "--a-nnue-model",
        str(spec["a_model"]),
        "--b-name",
        spec["b_name"],
        "--b-nnue-model",
        str(spec["b_model"]),
    ]
    start_process("match-" + spec["key"], command, spec["workers"])


def main() -> int:
    for path in (EXP, LOGS, PIDS, MODELS):
        path.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit()))
    log("ORCHESTRATOR_START")
    while True:
        training_jobs = initialized_training_jobs()
        active_train = 0
        for job in training_jobs:
            if pid_alive(PIDS / ("train-" + job["key"] + ".pid")):
                active_train += 1
        for job in training_jobs:
            if active_train >= MAX_ACTIVE_TRAINING:
                break
            if training_dir(job).joinpath("final.npz").is_file():
                continue
            pid_path = PIDS / ("train-" + job["key"] + ".pid")
            if pid_alive(pid_path):
                continue
            launch_training_job(job)
            if pid_alive(pid_path):
                active_train += 1
        capture_epoch_models(training_jobs)

        active_train = 0
        for job in training_jobs:
            if pid_alive(PIDS / ("train-" + job["key"] + ".pid")):
                active_train += 1

        specs = match_specs(training_jobs)
        active_match_workers = 0
        for spec in specs:
            if read_match_summary(spec["job_dir"]) is None and pid_alive(
                PIDS / ("match-" + spec["key"] + ".pid")
            ):
                active_match_workers += spec["workers"]
        for spec in specs:
            if active_match_workers >= 20:
                break
            if read_match_summary(spec["job_dir"]) is not None:
                continue
            if pid_alive(PIDS / ("match-" + spec["key"] + ".pid")):
                continue
            if active_match_workers + spec["workers"] <= 20:
                launch_match(spec)
                if pid_alive(PIDS / ("match-" + spec["key"] + ".pid")):
                    active_match_workers += spec["workers"]

        generation_state = None
        current_step = None
        for step in generation_steps():
            if step.get("paused"):
                continue
            if not generation_gate_open(step):
                break
            if view_path(step).is_file():
                continue
            counts = generation_counts(step)
            if counts is not None and counts["complete"]:
                derive_view(step, OLD_D4)
                continue
            current_step = step
            generation_state = counts
            break

        if current_step is not None:
            available = MAX_CORES - active_train - 20 - 1
            if available < 0:
                available = 0
            if generation_counts(current_step) is None:
                launch_generation(current_step, available)
            elif not pid_alive(PIDS / (current_step["key"] + ".pid")):
                launch_generation(current_step, available)
            update_generation_workers(current_step, available)
            generation_state = generation_counts(current_step)

        status = {
            "updated": timestamp(),
            "active_training": active_train,
            "active_match_workers": active_match_workers,
            "generation": {
                "key": current_step["key"] if current_step else None,
                "counts": generation_state,
                "workers": max(0, MAX_CORES - active_train - 20 - 1),
            },
            "training": {},
            "matches": {},
        }
        for job in training_jobs:
            run_dir = training_dir(job)
            status["training"][job["key"]] = {
                "alive": pid_alive(PIDS / ("train-" + job["key"] + ".pid")),
                "final": (run_dir / "final.npz").is_file(),
                "best": (run_dir / "best.npz").is_file(),
            }
        for spec in specs:
            summary = read_match_summary(spec["job_dir"])
            if summary is not None:
                status["matches"][spec["key"]] = summary
            elif pid_alive(PIDS / ("match-" + spec["key"] + ".pid")):
                status["matches"][spec["key"]] = {"running": True}
        write_json(EXP / "status.json", status)
        time.sleep(10)


if __name__ == "__main__":
    raise SystemExit(main())
