from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Iterable, Optional, Sequence

from chinese_chess.training.server_jobs import comparison_summary
from chinese_chess.training.shard_data import write_json_atomic

REPORT_FORMAT = "chinese-chess-match-report"
REPORT_VERSION = 1


def _catalog_path(value: Path) -> Path:
    path = Path(value)
    if path.is_dir():
        path = path / "result.catalog.json"
    return path


def load_comparison_catalog(value: Path) -> dict:
    path = _catalog_path(value)
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if (
        catalog.get("format") != "chinese-chess-comparison-catalog"
        or catalog.get("version") != 1
        or not isinstance(catalog.get("games"), list)
        or not isinstance(catalog.get("settings"), dict)
    ):
        raise ValueError("unsupported comparison catalog: {}".format(path))
    return catalog


def paired_bootstrap_interval(
    pair_values: Iterable[dict],
    seed: int = 20261222,
    resamples: int = 10_000,
) -> Optional[dict]:
    if resamples < 1:
        raise ValueError("resamples must be positive")
    usable = [
        value
        for value in pair_values
        if int(value["decided"]) > 0
    ]
    if not usable:
        return None
    generator = random.Random(seed)
    values = []
    count = len(usable)
    for _ in range(resamples):
        points = 0.0
        decided = 0
        for _ in range(count):
            pair = usable[generator.randrange(count)]
            points += pair["points"]
            decided += pair["decided"]
        values.append(points / decided)
    values.sort()
    return {
        "low": values[int(0.025 * (len(values) - 1))],
        "high": values[int(0.975 * (len(values) - 1))],
        "level": 0.95,
        "method": "paired cluster bootstrap over opening pairs",
        "pairs": count,
        "resamples": resamples,
        "seed": seed,
    }


def _pair_values(packets: dict[int, dict]) -> list[dict]:
    grouped: dict[str, dict] = {}
    for packet in packets.values():
        entry = grouped.setdefault(
            str(packet["pair_id"]),
            {"points": 0.0, "decided": 0},
        )
        winner = packet.get("winner")
        if winner is None:
            if packet.get("reason") != "unresolved":
                entry["decided"] += 1
                entry["points"] += 0.5
            continue
        entry["decided"] += 1
        if winner == packet["a_side"]:
            entry["points"] += 1.0
    return list(grouped.values())


def build_match_report(
    catalogs: Sequence[Path],
    seed: int = 20261222,
    resamples: int = 10_000,
) -> dict:
    if not catalogs:
        raise ValueError("at least one comparison catalog is required")
    loaded = [
        (Path(value), load_comparison_catalog(value))
        for value in catalogs
    ]
    settings = loaded[0][1]["settings"]
    canonical = json.dumps(settings, sort_keys=True, ensure_ascii=False)
    for path, catalog in loaded[1:]:
        other = json.dumps(
            catalog["settings"],
            sort_keys=True,
            ensure_ascii=False,
        )
        if other != canonical:
            raise ValueError(
                "comparison settings do not match: {}".format(path)
            )

    combined: dict[int, dict] = {}
    batches = []
    next_id = 0
    for batch_index, (path, catalog) in enumerate(loaded, 1):
        local: dict[int, dict] = {}
        for game_index, game in enumerate(catalog["games"]):
            local[game_index] = game
            packet = dict(game)
            packet["task_id"] = next_id
            packet["pair_id"] = "batch-{}-{}".format(
                batch_index,
                game["pair_id"],
            )
            combined[next_id] = packet
            next_id += 1
        batches.append(
            {
                "path": str(path),
                "summary": comparison_summary(local),
            }
        )

    return {
        "format": REPORT_FORMAT,
        "version": REPORT_VERSION,
        "sources": [str(path) for path, _ in loaded],
        "settings": settings,
        "summary": comparison_summary(combined),
        "paired_bootstrap_95ci": paired_bootstrap_interval(
            _pair_values(combined),
            seed,
            resamples,
        ),
        "batches": batches,
    }


def _positive(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Combine compatible comparison catalogs and report score rates "
            "with a paired opening bootstrap interval"
        )
    )
    parser.add_argument("catalogs", type=Path, nargs="+")
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument(
        "--resamples",
        type=_positive,
        default=10_000,
    )
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    report = build_match_report(
        args.catalogs,
        args.seed,
        args.resamples,
    )
    if args.output is not None:
        write_json_atomic(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
