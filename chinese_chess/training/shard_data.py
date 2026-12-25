from __future__ import annotations

import hashlib
import json
import os
import struct
import zlib
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from chinese_chess.core.position import Position
from chinese_chess.training.training_data import TrainingDataError, TrainingSample

SHARD_MAGIC = b"CHNSHRD1"
CATALOG_VERSION = 2
CATALOG_FORMAT = "chinese-chess-shard-catalog"
FRAME_HEADER = struct.Struct("<II")
MAX_FRAME_BYTES = 128 * 1024 * 1024


class ShardContents:
    def __init__(
        self,
        packets: Sequence[dict],
        warnings: Sequence[str],
    ) -> None:
        self.packets = tuple(packets)
        self.warnings = tuple(warnings)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def create_shard(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(SHARD_MAGIC)
        stream.flush()
        os.fsync(stream.fileno())


def append_packet(stream, packet: Mapping) -> None:
    payload = json.dumps(
        packet,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    checksum = zlib.crc32(payload) & 0xFFFFFFFF
    stream.write(FRAME_HEADER.pack(len(payload), checksum))
    stream.write(payload)
    stream.flush()
    os.fsync(stream.fileno())


def read_shard(path: Path) -> ShardContents:
    path = Path(path)
    packets: List[dict] = []
    warnings: List[str] = []
    with path.open("rb") as stream:
        magic = stream.read(len(SHARD_MAGIC))
        if magic != SHARD_MAGIC:
            raise TrainingDataError("invalid shard magic: {}".format(path))
        while True:
            header = stream.read(FRAME_HEADER.size)
            if not header:
                break
            if len(header) != FRAME_HEADER.size:
                warnings.append("incomplete frame header at end of shard")
                break
            length, expected_crc = FRAME_HEADER.unpack(header)
            if length > MAX_FRAME_BYTES:
                warnings.append("invalid frame length at end of shard")
                break
            payload = stream.read(length)
            if len(payload) != length:
                warnings.append("incomplete frame body at end of shard")
                break
            if (zlib.crc32(payload) & 0xFFFFFFFF) != expected_crc:
                warnings.append("frame checksum mismatch at end of shard")
                break
            try:
                packet = json.loads(payload.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise TrainingDataError(
                    "invalid packet JSON in {}: {}".format(path, exc)
                ) from exc
            if not isinstance(packet, dict):
                raise TrainingDataError("shard packet must be an object")
            packets.append(packet)
    return ShardContents(packets, warnings)


def sample_to_dict(sample: TrainingSample) -> dict:
    position = sample.position
    return {
        "fen": position.fen(),
        "outcome": sample.outcome,
        "search_score": sample.search_score,
        "depth": sample.depth,
        "nodes": sample.nodes,
        "sequence_index": sample.sequence_index,
        "move_from": sample.move_from,
        "move_to": sample.move_to,
        "opening_id": sample.opening_id,
        "game_id": sample.game_id,
        "outcome_labeled": bool(sample.outcome_labeled),
    }


def sample_from_dict(
    value: Mapping,
    outcome_labeled: Optional[bool] = None,
) -> TrainingSample:
    position = Position.from_fen(str(value["fen"]))
    labeled = (
        bool(value.get("outcome_labeled", True))
        if outcome_labeled is None
        else bool(outcome_labeled)
    )
    return TrainingSample(
        position,
        int(value["outcome"]),
        int(value["search_score"]),
        int(value["depth"]),
        int(value["nodes"]),
        int(value["sequence_index"]),
        int(value["move_from"]),
        int(value["move_to"]),
        str(value["opening_id"]),
        str(value["game_id"]),
        labeled,
    )


def _packet_samples(packet: Mapping) -> Tuple[TrainingSample, ...]:
    outcome_labeled = bool(
        packet.get(
            "outcome_labeled",
            packet.get("winner") is not None,
        )
    )
    return tuple(
        sample_from_dict(value, outcome_labeled)
        for value in packet["samples"]
    )


def _position_key(sample: TrainingSample) -> Tuple[Tuple[int, ...], int]:
    return tuple(sample.position.pieces), sample.position.side


def diagnose_packets(packets: Iterable[dict]) -> dict:
    unique_packets: Dict[int, dict] = {}
    duplicate_task_records = 0
    for packet in packets:
        task_id = int(packet["task_id"])
        if task_id in unique_packets:
            duplicate_task_records += 1
            continue
        unique_packets[task_id] = packet

    labels: Dict[Tuple[Tuple[int, ...], int], dict] = {}
    reasons = Counter()
    results = Counter()
    raw_games_by_family = Counter()
    eligible_games_by_family = Counter()
    sample_occurrences_by_family = Counter()
    occurrences = 0
    outcome_labeled_samples = 0
    rule_sensitive_samples = 0
    perturbation_audited_games = 0
    perturbation_triggered_games = 0
    perturbation_events = 0
    for task_id in sorted(unique_packets):
        packet = unique_packets[task_id]
        reason = str(packet.get("reason", "unknown"))
        reasons[reason] += 1
        results[str(packet.get("result", "unknown"))] += 1
        family = str(packet.get("opening_family") or "unclassified")
        raw_games_by_family[family] += 1
        samples = _packet_samples(packet)
        outcome_labeled = bool(
            packet.get(
                "outcome_labeled",
                packet.get("winner") is not None,
            )
        )
        rule_sensitive = (
            packet.get("search_label_scope") == "rule_sensitive"
        )
        if packet.get("formal_data_eligible") and packet.get("winner") is not None:
            eligible_games_by_family[family] += 1
        perturbation = packet.get("root_perturbation")
        if isinstance(perturbation, dict):
            perturbation_audited_games += 1
            trigger_count = int(perturbation.get("trigger_count", 0))
            perturbation_events += trigger_count
            if trigger_count > 0:
                perturbation_triggered_games += 1
        for sample in samples:
            occurrences += 1
            if outcome_labeled:
                outcome_labeled_samples += 1
            if rule_sensitive:
                rule_sensitive_samples += 1
            sample_occurrences_by_family[family] += 1
            entry = labels.setdefault(
                _position_key(sample),
                {"outcomes": set(), "scores": set(), "count": 0},
            )
            if outcome_labeled:
                entry["outcomes"].add(sample.outcome)
            entry["scores"].add(sample.search_score)
            entry["count"] += 1

    outcome_conflicts = sum(
        len(entry["outcomes"]) > 1 for entry in labels.values()
    )
    score_conflicts = sum(
        len(entry["scores"]) > 1 for entry in labels.values()
    )
    repeated_occurrences = sum(
        entry["count"] for entry in labels.values() if entry["count"] > 1
    )
    families = sorted(raw_games_by_family)
    diagnostics = {
        "task_records": len(unique_packets) + duplicate_task_records,
        "unique_tasks": len(unique_packets),
        "accidental_duplicate_task_records": duplicate_task_records,
        "games": len(unique_packets),
        "eligible_games": sum(eligible_games_by_family.values()),
        "results": dict(sorted(results.items())),
        "termination_reasons": dict(sorted(reasons.items())),
        "sample_occurrences": occurrences,
        "score_labeled_samples": occurrences,
        "outcome_labeled_samples": outcome_labeled_samples,
        "rule_sensitive_score_samples": rule_sensitive_samples,
        "unique_positions": len(labels),
        "repeated_position_occurrences": repeated_occurrences,
        "natural_duplicate_occurrences": occurrences - len(labels),
        "positions_with_conflicting_outcomes": outcome_conflicts,
        "positions_with_conflicting_search_scores": score_conflicts,
        "by_family": {
            family: {
                "raw_games": raw_games_by_family[family],
                "eligible_games": eligible_games_by_family[family],
                "sample_occurrences": sample_occurrences_by_family[family],
            }
            for family in families
        },
        "policy": (
            "All played positions are retained for score supervision; "
            "outcome labels are masked on unresolved games and rule-boundary "
            "scores are flagged but not discarded. Natural repeated positions "
            "are retained. "
            "A repeated task id is treated as an interrupted write retry "
            "and only its first complete packet is used for training."
        ),
    }
    if perturbation_audited_games:
        diagnostics["root_perturbation"] = {
            "audited_games": perturbation_audited_games,
            "triggered_games": perturbation_triggered_games,
            "events": perturbation_events,
            "mean_events_per_game": (
                perturbation_events / perturbation_audited_games
            ),
        }
    return diagnostics


def build_catalog_document(
    job: Mapping,
    shard_entries: Sequence[Mapping],
    diagnostics: Mapping,
) -> dict:
    settings = {
        "depth": job["depth"],
        "max_plies": job["max_plies"],
        "nodes_per_move": job["nodes_per_move"],
        "engines": job["engines"],
        "search_profile": job["search_profile"],
        "ruleset": job["ruleset"],
    }
    if job.get("root_perturbation"):
        settings["root_perturbation"] = job["root_perturbation"]
    return {
        "format": CATALOG_FORMAT,
        "version": CATALOG_VERSION,
        "dataset_role": job["dataset_role"],
        "job_fingerprint": job["fingerprint"],
        "settings": settings,
        "shards": list(shard_entries),
        "diagnostics": dict(diagnostics),
        "training_policy": (
            "Natural repeated positions are retained. Only duplicate task "
            "packets caused by an interrupted write are ignored."
        ),
    }


def write_json_atomic(path: Path, document: Mapping) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        ".{}.{}.tmp".format(path.name, os.getpid())
    )
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(document, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def is_shard_catalog(path: Path) -> bool:
    path = Path(path)
    if not path.name.endswith(".catalog.json"):
        return False
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        isinstance(value, dict)
        and value.get("format") == CATALOG_FORMAT
        and value.get("version") == CATALOG_VERSION
    )


def load_shard_catalog(
    path: Path,
) -> Tuple[dict, Tuple[TrainingSample, ...]]:
    path = Path(path).resolve()
    document = json.loads(path.read_text(encoding="utf-8"))
    if (
        document.get("format") != CATALOG_FORMAT
        or document.get("version") != CATALOG_VERSION
    ):
        raise TrainingDataError("unsupported shard catalog")
    entries = document.get("shards")
    if not isinstance(entries, list):
        raise TrainingDataError("shard catalog has no shard list")
    seen_tasks = set()
    samples: List[TrainingSample] = []
    for entry in entries:
        shard_path = path.parent / str(entry["path"])
        if not shard_path.is_file():
            raise TrainingDataError(
                "catalog shard does not exist: {}".format(shard_path)
            )
        if sha256_file(shard_path) != entry["sha256"]:
            raise TrainingDataError(
                "catalog shard hash mismatch: {}".format(shard_path)
            )
        contents = read_shard(shard_path)
        for packet in contents.packets:
            task_id = int(packet["task_id"])
            if task_id in seen_tasks:
                continue
            seen_tasks.add(task_id)
            samples.extend(_packet_samples(packet))
    metadata = {
        "dataset_role": document["dataset_role"],
        "settings": document["settings"],
        "samples": len(samples),
        "shard_catalog": True,
    }
    return metadata, tuple(samples)
