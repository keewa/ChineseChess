from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

from .training_data import sha256_file

GATE_VERSION = 1


class HeldoutGateError(ValueError):
    pass


def _resolve(base: Path, text: str) -> Path:
    path = Path(text)
    return path if path.is_absolute() else base / path


def _load_object(path: Path, label: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HeldoutGateError(
            "cannot read {}: {}".format(label, exc)
        ) from exc
    if not isinstance(value, dict):
        raise HeldoutGateError("{} must be an object".format(label))
    return value


def _verify_hash(entry: dict, base: Path, label: str) -> Path:
    if not isinstance(entry, dict):
        raise HeldoutGateError("{} entry is invalid".format(label))
    path_text = entry.get("path")
    expected = entry.get("sha256")
    if not isinstance(path_text, str) or not isinstance(expected, str):
        raise HeldoutGateError(
            "{} requires path and sha256".format(label)
        )
    path = _resolve(base, path_text)
    if not path.is_file():
        raise HeldoutGateError("{} file does not exist: {}".format(label, path))
    actual = sha256_file(path)
    if actual != expected:
        raise HeldoutGateError(
            "{} hash mismatch: expected {}, got {}".format(
                label,
                expected,
                actual,
            )
        )
    return path


def validate_heldout_approval(
    approval_path: Path,
    model_paths: Sequence[Optional[Path]],
    depth: int,
    max_plies: int,
    node_limit: Optional[int],
) -> dict:
    approval_path = Path(approval_path).resolve()
    base = approval_path.parent
    approval = _load_object(approval_path, "heldout approval")
    if approval.get("gate_version") != GATE_VERSION:
        raise HeldoutGateError("unsupported heldout gate version")
    checks = approval.get("checks")
    required_checks = ("coverage", "features", "development")
    if not isinstance(checks, dict) or any(
        checks.get(name) is not True for name in required_checks
    ):
        raise HeldoutGateError(
            "coverage, features, and development checks must all pass"
        )
    frozen = approval.get("frozen_config")
    expected_frozen = {
        "depth": depth,
        "max_plies": max_plies,
        "nodes_per_move": node_limit,
    }
    if frozen != expected_frozen:
        raise HeldoutGateError(
            "frozen config mismatch: expected {!r}, got {!r}".format(
                expected_frozen,
                frozen,
            )
        )

    candidate = approval.get("candidate_model")
    candidate_path = _verify_hash(
        candidate,
        base,
        "candidate model",
    )
    candidate_hash = candidate["sha256"]
    engine_name = candidate.get("engine_name")
    if not isinstance(engine_name, str) or not engine_name:
        raise HeldoutGateError("candidate engine_name is required")
    supplied_hashes = set()
    for model_path in model_paths:
        if model_path is None:
            continue
        path = Path(model_path).resolve()
        if path.is_file():
            supplied_hashes.add(sha256_file(path))
    if candidate_hash not in supplied_hashes:
        raise HeldoutGateError(
            "candidate model hash does not match either comparison engine"
        )

    data_manifests = approval.get("data_manifests")
    if not isinstance(data_manifests, list) or not data_manifests:
        raise HeldoutGateError(
            "heldout approval requires coverage-gated data manifests"
        )
    for index, entry in enumerate(data_manifests):
        manifest_path = _verify_hash(
            entry,
            base,
            "data manifest {}".format(index),
        )
        manifest = _load_object(
            manifest_path,
            "data manifest {}".format(index),
        )
        coverage = manifest.get("generation", {}).get("coverage")
        if not isinstance(coverage, dict) or not coverage.get(
            "total_unique_positions"
        ):
            raise HeldoutGateError(
                "data manifest {} has no actual coverage report".format(
                    index
                )
            )

    feature_entry = approval.get("feature_report")
    feature_path = _verify_hash(
        feature_entry,
        base,
        "feature report",
    )
    feature_report = _load_object(feature_path, "feature report")
    if feature_report.get("model_evaluated") is not True:
        raise HeldoutGateError(
            "feature report must include model-based loss cohorts"
        )

    development_entry = approval.get("development_report")
    development_path = _verify_hash(
        development_entry,
        base,
        "development report",
    )
    development = _load_object(development_path, "development report")
    settings = development.get("settings")
    games = development.get("games")
    if (
        not isinstance(settings, dict)
        or settings.get("mode") != "comparison"
        or not isinstance(games, list)
        or not games
    ):
        raise HeldoutGateError("development report is not a valid comparison")
    opening_splits = settings.get("opening_splits")
    if not isinstance(opening_splits, dict):
        raise HeldoutGateError(
            "development report lacks fixed opening assignments"
        )
    for game in games:
        if not isinstance(game, dict):
            raise HeldoutGateError("invalid development game record")
        opening = game.get("opening")
        if opening_splits.get(opening) != "development":
            raise HeldoutGateError(
                "development report contains non-development opening {!r}".format(
                    opening
                )
            )
        engines = game.get("engines", {})
        if engine_name not in engines.values():
            raise HeldoutGateError(
                "development report does not include candidate engine"
            )

    return {
        "approval_path": str(approval_path),
        "approval_sha256": sha256_file(approval_path),
        "candidate_engine_name": engine_name,
        "candidate_model_sha256": candidate_hash,
        "development_report": str(development_path),
        "feature_report": str(feature_path),
        "data_manifest_count": len(data_manifests),
    }
