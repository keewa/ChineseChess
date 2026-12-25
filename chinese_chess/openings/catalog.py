from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

from chinese_chess.openings.game_file import Opening, load_openings, opening_position
from chinese_chess.core.position import Position, START_FEN

SELECTION_VERSION = "wxf_iccs_12ply_stratified_v1"
WEIGHTED_SELECTION_VERSION = "wxf_iccs_12ply_frequency_mix_v2"
MOVE_PATTERN = re.compile(r"\b([A-Ia-i][0-9])-([A-Ia-i][0-9])\b")
HEADER_PATTERN = re.compile(r'^\[([A-Za-z]+)\s+"(.*)"\]$')
RESULT_LINES = {"1-0", "0-1", "1/2-1/2", "*"}
REQUIRED_PLIES = 12


class IccsGame(NamedTuple):
    index: int
    headers: Dict[str, str]
    moves: Tuple[str, ...]


class CatalogSelection(NamedTuple):
    openings: Tuple[Opening, ...]
    manifest: dict


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def iter_iccs_games(path: Path) -> Iterator[IccsGame]:
    headers: Dict[str, str] = {}
    moves: List[str] = []
    active = False
    terminated = False
    index = 0
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        for raw_line in stream:
            line = raw_line.strip()
            if line.startswith("[Game "):
                if active:
                    if terminated and moves:
                        yield IccsGame(index, dict(headers), tuple(moves))
                    index += 1
                else:
                    index = 1
                headers = {}
                moves = []
                active = True
                terminated = False
                continue
            if not active:
                continue
            if line in RESULT_LINES:
                terminated = True
                continue
            header_match = HEADER_PATTERN.match(line)
            if header_match:
                headers[header_match.group(1)] = header_match.group(2)
                continue
            if not terminated and line:
                for start_square, end_square in MOVE_PATTERN.findall(line):
                    moves.append(
                        (start_square + end_square).lower()
                    )
    if active and terminated and moves:
        yield IccsGame(index, dict(headers), tuple(moves))


def classify_opening(moves: Sequence[str]) -> str:
    if len(moves) < REQUIRED_PLIES:
        return "unclassified"
    first = moves[0]
    if first in {"c3c4", "g3g4", "e3e4"}:
        return "immortal_guide"
    if first in {"g0e2", "c0e2", "g0i2", "c0a2"}:
        return "flying_elephant"
    if first in {"b0c2", "h0g2", "b0a2", "h0i2"}:
        return "horse_opening"
    if first in {"h2f2", "b2d2"}:
        return "advisor_corner_cannon"
    if first in {"h2d2", "b2f2"}:
        return "cross_palace_cannon"
    if first in {"h2e2", "b2e2"}:
        black_horse_starts = {
            move[:2]
            for move in moves[1:REQUIRED_PLIES:2]
            if move[:2] in {"b9", "h9"}
        }
        if len(black_horse_starts) == 2:
            return "central_cannon_vs_screen_horse"
        return "central_cannon_other"
    return "unclassified"


def _position_key(position: Position) -> Tuple[Tuple[int, ...], int]:
    return tuple(position.pieces), position.side


def _replay_prefix(moves: Sequence[str]) -> Optional[Position]:
    position = Position.from_fen(START_FEN)
    for coordinate in moves[:REQUIRED_PLIES]:
        move = next(
            (
                candidate
                for candidate in position.legal_moves()
                if candidate.coordinate() == coordinate
            ),
            None,
        )
        if move is None:
            return None
        position.push(move)
    return position


def _opening_as_dict(opening: Opening) -> dict:
    return {
        "name": opening.name,
        "source": opening.source,
        "reference": opening.reference,
        "family": opening.family,
        "fen": opening.fen,
        "moves": list(opening.moves),
    }


def select_wxf_catalog(
    source_path: Path,
    output_path: Path,
    existing_paths: Sequence[Path] = (),
    per_family: int = 100,
    max_games: int = 10_000,
    source_repository: str = "",
    source_commit: str = "",
) -> CatalogSelection:
    if per_family < 1 or max_games < 1:
        raise ValueError("per_family and max_games must be positive")
    catalog: List[Opening] = []
    seen_names = set()
    seen_positions = set()
    for path in existing_paths:
        for opening in load_openings(path):
            if opening.name in seen_names:
                continue
            key = _position_key(opening_position(opening))
            if key in seen_positions:
                continue
            catalog.append(opening)
            seen_names.add(opening.name)
            seen_positions.add(key)

    counts = Counter(
        opening.family or "unclassified" for opening in catalog
    )
    scan_report = Counter()
    scanned = 0
    for game in iter_iccs_games(source_path):
        if scanned >= max_games:
            break
        scanned += 1
        fen = game.headers.get("FEN")
        if fen != START_FEN:
            scan_report["nonstandard_start"] += 1
            continue
        position = _replay_prefix(game.moves)
        if position is None:
            scan_report["illegal_or_short"] += 1
            continue
        family = classify_opening(game.moves)
        if family == "unclassified":
            scan_report["unclassified"] += 1
            continue
        if counts[family] >= per_family:
            scan_report["family_full"] += 1
            continue
        key = _position_key(position)
        if key in seen_positions:
            scan_report["duplicate_position"] += 1
            continue
        name = "wxf_extended_{:06d}".format(game.index)
        event = game.headers.get("Event", "-")
        red = game.headers.get("Red", "-")
        black = game.headers.get("Black", "-")
        result = game.headers.get("Result", "-")
        catalog.append(
            Opening(
                name,
                tuple(game.moves[:REQUIRED_PLIES]),
                START_FEN,
                "wxf_public_games",
                (
                    "WXF-41743games.pgns game {}; "
                    "Event={}; Red={}; Black={}; Result={}"
                ).format(game.index, event, red, black, result),
                family,
            )
        )
        seen_names.add(name)
        seen_positions.add(key)
        counts[family] += 1
        scan_report["selected"] += 1
        if all(counts[family] >= per_family for family in counts):
            if len(counts) >= 7 and min(counts.values()) >= per_family:
                break

    source_sha256 = _sha256(source_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    provenance = {
        "selection_version": SELECTION_VERSION,
        "source_file": source_path.name,
        "source_file_sha256": source_sha256,
        "source_repository": source_repository,
        "source_commit": source_commit,
        "existing_paths": [str(path) for path in existing_paths],
        "scanned_games": scanned,
        "max_games": max_games,
        "per_family_target": per_family,
        "family_counts": dict(sorted(counts.items())),
        "scan_report": dict(sorted(scan_report.items())),
        "license_note": (
            "The original WXF/CGLemon source does not declare an explicit "
            "data license; retain attribution and verify redistribution "
            "terms before publishing."
        ),
    }
    document = {
        "provenance": provenance,
        "openings": [_opening_as_dict(opening) for opening in catalog],
    }
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=".{}.".format(output_path.name),
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(document, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    manifest_path = Path(str(output_path) + ".manifest.json")
    manifest_path.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return CatalogSelection(tuple(catalog), provenance)


def _weighted_rank(seed: int, name: str, weight: int) -> float:
    digest = hashlib.sha256(
        "{}:{}".format(seed, name).encode("utf-8")
    ).digest()
    unit = (
        int.from_bytes(digest[:8], "big") + 1.0
    ) / (2.0 ** 64 + 1.0)
    return -math.log(unit) / weight


def _proportional_counts(
    total: int,
    weights: Dict[str, int],
) -> Dict[str, int]:
    weight_sum = sum(weights.values())
    if weight_sum <= 0:
        raise ValueError("at least one positive sampling weight is required")
    families = sorted(weights)
    exact = {
        family: total * weights[family] / weight_sum
        for family in families
    }
    counts = {
        family: int(math.floor(exact[family]))
        for family in families
    }
    remainder = total - sum(counts.values())
    ranked = sorted(
        families,
        key=lambda family: (-(exact[family] - counts[family]), family),
    )
    for family in ranked[:remainder]:
        counts[family] += 1
    return counts


def _coverage_counts(
    total: int,
    families: Sequence[str],
    seed: int,
) -> Dict[str, int]:
    base, remainder = divmod(total, len(families))
    counts = {family: base for family in families}
    ranked = sorted(
        families,
        key=lambda family: hashlib.sha256(
            "{}:coverage:{}".format(seed, family).encode("utf-8")
        ).digest(),
    )
    for family in ranked[:remainder]:
        counts[family] += 1
    return counts


def sample_weighted_catalog(
    source_path: Path,
    output_path: Path,
    total: int = 2800,
    coverage_fraction: float = 0.20,
    max_games: int = 41_743,
    seed: int = 20_261_216,
    source_repository: str = "",
    source_commit: str = "",
) -> CatalogSelection:
    if total < 1 or max_games < 1:
        raise ValueError("total and max_games must be positive")
    if not 0.0 <= coverage_fraction < 1.0:
        raise ValueError("coverage_fraction must be in [0, 1)")
    occurrences: Counter = Counter()
    candidates: Dict[Tuple[Tuple[int, ...], int], dict] = {}
    scan_report: Counter = Counter()
    scanned = 0
    for game in iter_iccs_games(source_path):
        if scanned >= max_games:
            break
        scanned += 1
        if game.headers.get("FEN") != START_FEN:
            scan_report["nonstandard_start"] += 1
            continue
        position = _replay_prefix(game.moves)
        if position is None:
            scan_report["illegal_or_short"] += 1
            continue
        family = classify_opening(game.moves)
        if family == "unclassified":
            scan_report["unclassified"] += 1
            continue
        occurrences[family] += 1
        key = _position_key(position)
        if key in candidates:
            candidates[key]["weight"] += 1
            continue
        name = "wxf_sample_{:06d}".format(game.index)
        event = game.headers.get("Event", "-")
        red = game.headers.get("Red", "-")
        black = game.headers.get("Black", "-")
        result = game.headers.get("Result", "-")
        candidates[key] = {
            "weight": 1,
            "opening": Opening(
                name,
                tuple(game.moves[:REQUIRED_PLIES]),
                START_FEN,
                "wxf_public_games",
                (
                    "WXF-41743games.pgns game {}; "
                    "Event={}; Red={}; Black={}; Result={}"
                ).format(game.index, event, red, black, result),
                family,
            ),
        }

    families = sorted(occurrences)
    if not families:
        raise ValueError("source contains no classified openings")
    by_family: Dict[str, List[dict]] = {
        family: [] for family in families
    }
    for candidate in candidates.values():
        family = candidate["opening"].family
        by_family[family].append(candidate)

    coverage_total = int(round(total * coverage_fraction))
    natural_total = total - coverage_total
    natural_counts = _proportional_counts(
        natural_total,
        {family: occurrences[family] for family in families},
    )
    coverage_counts = _coverage_counts(
        coverage_total,
        families,
        seed,
    )
    quotas = {
        family: natural_counts[family] + coverage_counts[family]
        for family in families
    }
    for family in families:
        if quotas[family] > len(by_family[family]):
            raise ValueError(
                "{} quota {} exceeds {} unique candidates".format(
                    family,
                    quotas[family],
                    len(by_family[family]),
                )
            )

    selected: List[Opening] = []
    for family in families:
        ranked = sorted(
            by_family[family],
            key=lambda candidate: _weighted_rank(
                seed,
                candidate["opening"].name,
                candidate["weight"],
            ),
        )
        selected.extend(
            candidate["opening"] for candidate in ranked[:quotas[family]]
        )

    source_sha256 = _sha256(source_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    provenance = {
        "selection_version": WEIGHTED_SELECTION_VERSION,
        "source_file": source_path.name,
        "source_file_sha256": source_sha256,
        "source_repository": source_repository,
        "source_commit": source_commit,
        "scanned_games": scanned,
        "max_games": max_games,
        "target_openings": total,
        "coverage_fraction": coverage_fraction,
        "natural_fraction": 1.0 - coverage_fraction,
        "seed": seed,
        "observed_occurrences": {
            family: occurrences[family] for family in families
        },
        "observed_unique_openings": {
            family: len(by_family[family]) for family in families
        },
        "natural_counts": natural_counts,
        "coverage_counts": coverage_counts,
        "family_counts": quotas,
        "scan_report": dict(sorted(scan_report.items())),
        "sampling_note": (
            "Most seats follow observed occurrence frequency. The smaller "
            "coverage share is split across families to prevent absence; "
            "it is not an equal-weight training rule."
        ),
        "license_note": (
            "The original WXF/CGLemon source does not declare an explicit "
            "data license; retain attribution and verify redistribution "
            "terms before publishing."
        ),
    }
    document = {
        "provenance": provenance,
        "openings": [_opening_as_dict(opening) for opening in selected],
    }
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=".{}.".format(output_path.name),
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(document, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    manifest_path = Path(str(output_path) + ".manifest.json")
    manifest_path.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return CatalogSelection(tuple(selected), provenance)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def _coverage_fraction(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed < 1.0:
        raise argparse.ArgumentTypeError("must be in [0, 1)")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Select traceable WXF ICCS opening prefixes",
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--existing", type=Path, action="append", default=[])
    parser.add_argument("--per-family", type=_positive_int, default=100)
    parser.add_argument("--max-games", type=_positive_int, default=10_000)
    parser.add_argument("--weighted-total", type=_positive_int)
    parser.add_argument(
        "--coverage-fraction",
        type=_coverage_fraction,
        default=0.20,
    )
    parser.add_argument("--seed", type=int, default=20_261_216)
    parser.add_argument("--source-repository", default="")
    parser.add_argument("--source-commit", default="")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.weighted_total is not None:
        if args.existing:
            raise ValueError(
                "--existing is only supported by the legacy quota selector"
            )
        selection = sample_weighted_catalog(
            args.source,
            args.output,
            args.weighted_total,
            args.coverage_fraction,
            args.max_games,
            args.seed,
            args.source_repository,
            args.source_commit,
        )
    else:
        selection = select_wxf_catalog(
            args.source,
            args.output,
            args.existing,
            args.per_family,
            args.max_games,
            args.source_repository,
            args.source_commit,
        )
    print(
        json.dumps(
            selection.manifest,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
