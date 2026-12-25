from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Iterable, NamedTuple, Optional, Sequence

from chinese_chess.openings.game_file import (
    Opening,
    load_openings,
    opening_position,
)
from chinese_chess.training.selfplay import generate_synthetic_openings
from chinese_chess.training.shard_data import sha256_file, write_json_atomic

SYNTHETIC_POOL_SOURCE = "synthetic_legal_v1"


class PoolSpec(NamedTuple):
    version: str
    count: int
    seed: int
    purpose: str


def _position_key(position) -> tuple[tuple[int, ...], int]:
    return tuple(position.pieces), int(position.side)


def _opening_from_mapping(item: dict) -> Opening:
    return Opening(
        str(item["name"]),
        tuple(str(move) for move in item.get("moves", ())),
        str(item["fen"]),
        str(item.get("source", "file")),
        str(item.get("reference", "")),
        str(item.get("family", "")),
    )


def _opening_files(paths: Iterable[Path]) -> Iterable[Path]:
    for source in paths:
        source = Path(source)
        if source.is_dir():
            yield from sorted(source.glob("*.json"))
        elif source.is_file():
            yield source
        else:
            raise FileNotFoundError(source)


def _is_opening_document(path: Path) -> bool:
    if path.name.endswith(".manifest.json"):
        return False
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if isinstance(value, list):
        return bool(value)
    return (
        isinstance(value, dict)
        and isinstance(value.get("openings"), list)
        and bool(value["openings"])
    )


def collect_known_positions(
    opening_sources: Iterable[Path],
    match_directories: Iterable[Path] = (),
) -> tuple[set[tuple[tuple[int, ...], int]], dict]:
    known: set[tuple[tuple[int, ...], int]] = set()
    opening_files = 0
    match_jobs = 0
    for path in _opening_files(opening_sources):
        if not _is_opening_document(path):
            continue
        openings = load_openings(path)
        for opening in openings:
            known.add(_position_key(opening_position(opening)))
        opening_files += 1
    for directory in match_directories:
        directory = Path(directory)
        if not directory.exists():
            continue
        for job_path in sorted(directory.glob("*/job.json")):
            try:
                job = json.loads(job_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            items = job.get("selected_openings") or []
            if not isinstance(items, list):
                continue
            match_jobs += 1
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    opening = _opening_from_mapping(item)
                    known.add(_position_key(opening_position(opening)))
                except (KeyError, TypeError, ValueError):
                    continue
    return known, {
        "opening_files": opening_files,
        "match_jobs": match_jobs,
        "known_positions": len(known),
    }


def parse_pool_spec(value: str) -> PoolSpec:
    try:
        version, count_text, seed_text, purpose = value.split(":", 3)
        count = int(count_text)
        seed = int(seed_text)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "pool spec must be version:count:seed:purpose"
        ) from exc
    if not version or "/" in version or "\\" in version:
        raise ValueError("pool version must be a simple non-empty name")
    if count < 1:
        raise ValueError("pool count must be positive")
    if not purpose:
        raise ValueError("pool purpose must not be empty")
    return PoolSpec(version, count, seed, purpose)


def generate_fresh_pools(
    specs: Sequence[PoolSpec],
    output_dir: Path,
    known_positions: set[tuple[tuple[int, ...], int]],
    known_sources: Optional[dict] = None,
    generated_pool: int = 900,
    generator: Callable[[int, int], Sequence[Opening]] = (
        generate_synthetic_openings
    ),
) -> list[dict]:
    if generated_pool < 1:
        raise ValueError("generated pool must be positive")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    batch_start_known = len(known_positions)
    records = []
    for spec in specs:
        path = output_dir / "fresh-synthetic-{}-{}.json".format(
            spec.count,
            spec.version,
        )
        if path.exists():
            document = json.loads(path.read_text(encoding="utf-8"))
            provenance = document.get("provenance", {})
            if (
                int(provenance.get("seed", spec.seed)) != spec.seed
                or int(provenance.get("openings", spec.count)) != spec.count
            ):
                raise ValueError(
                    "existing pool {} does not match requested spec".format(path)
                )
            for item in document.get("openings", []):
                opening = _opening_from_mapping(item)
                known_positions.add(_position_key(opening_position(opening)))
            records.append(
                {
                    "version": spec.version,
                    "path": str(path),
                    "exists": True,
                    "sha256": sha256_file(path),
                }
            )
            continue

        generated = list(generator(generated_pool, spec.seed))
        eligible = []
        for opening in generated:
            key = _position_key(opening_position(opening))
            if key not in known_positions:
                eligible.append(opening)
        if len(eligible) < spec.count:
            raise RuntimeError(
                "{} only has {} eligible openings".format(
                    spec.version,
                    len(eligible),
                )
            )
        chosen = eligible[: spec.count]
        items = []
        for index, opening in enumerate(chosen, 1):
            key = _position_key(opening_position(opening))
            if key in known_positions:
                raise RuntimeError(
                    "opening overlap in {}".format(spec.version)
                )
            known_positions.add(key)
            items.append(
                {
                    "name": "synthetic_{}_{:03d}".format(
                        spec.version,
                        index,
                    ),
                    "moves": list(opening.moves),
                    "fen": opening.fen,
                    "source": "synthetic_filtered",
                    "reference": "seed={}; pool={}".format(
                        spec.seed,
                        spec.version,
                    ),
                    "family": "synthetic_filtered",
                }
            )
        document = {
            "provenance": {
                "source": SYNTHETIC_POOL_SOURCE,
                "seed": spec.seed,
                "plies": "8-11",
                "generated_pool": generated_pool,
                "eligible_pool": len(eligible),
                "excluded_known_positions": len(generated) - len(eligible),
                "known_position_count_before": len(known_positions)
                - spec.count,
                "known_position_count_batch_start": batch_start_known,
                "known_opening_sources": known_sources or {},
                "openings": len(items),
                "purpose": spec.purpose,
            },
            "openings": items,
        }
        write_json_atomic(path, document)
        record = {
            "version": spec.version,
            "path": str(path),
            "seed": spec.seed,
            "openings": len(items),
            "sha256": sha256_file(path),
            "purpose": spec.purpose,
            "exists": False,
        }
        records.append(record)
    return records


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate reproducible synthetic opening pools that do not "
            "overlap historical openings or used match jobs"
        )
    )
    parser.add_argument(
        "--spec",
        action="append",
        required=True,
        help="version:count:seed:purpose",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--openings-dir",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument(
        "--matches-dir",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument("--generated-pool", type=int, default=900)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    specs = [parse_pool_spec(value) for value in args.spec]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    opening_sources = [args.output_dir, *args.openings_dir]
    known, sources = collect_known_positions(
        opening_sources,
        args.matches_dir,
    )
    initial_known = len(known)
    records = generate_fresh_pools(
        specs,
        args.output_dir,
        known,
        sources,
        args.generated_pool,
    )
    print(
        json.dumps(
            {
                "initial_known_positions": initial_known,
                "final_known_positions": len(known),
                "outputs": records,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
