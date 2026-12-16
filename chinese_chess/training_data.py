from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, NamedTuple, Optional, Tuple

from .layout import (
    BLACK,
    PIECE_TYPE_COUNT,
    RED,
    SQUARE_COUNT,
)
from .position import Position

FORMAT_VERSION = 1
SPLIT_POLICY_VERSION = "family_stratified_v3"
REPRESENTATIVE_SPLIT_POLICY_VERSION = "frequency_stratified_v4"
SUPPORTED_SPLIT_POLICY_VERSIONS = (
    "family_stratified_v2",
    "family_stratified_v3",
    REPRESENTATIVE_SPLIT_POLICY_VERSION,
)
MAGIC = b"CHNTRN01"
HEADER = struct.Struct("<8sIIQII32s")
RECORD = struct.Struct("<45sBHIibBBBHIII".replace(" ", ""))
BOARD_BYTES = 45
MAX_STRING_BYTES = (1 << 16) - 1
OUTCOME_LOSS = -1
OUTCOME_DRAW = 0
OUTCOME_WIN = 1


class TrainingDataError(ValueError):
    pass


class TrainingSample(NamedTuple):
    position: Position
    outcome: int
    search_score: int
    depth: int
    nodes: int
    sequence_index: int
    move_from: int
    move_to: int
    opening_id: str
    game_id: str


class TrainingDataset(NamedTuple):
    metadata: dict
    samples: Tuple[TrainingSample, ...]


def _pack_board(position: Position) -> bytes:
    packed = bytearray(BOARD_BYTES)
    for square_index in range(SQUARE_COUNT):
        piece = position.piece_at(square_index)
        value = 0 if piece is None else piece + 1
        packed[square_index // 2] |= value << (4 * (square_index % 2))
    return bytes(packed)


def _unpack_position(
    packed: bytes,
    side: int,
    halfmove_clock: int,
    fullmove_number: int,
) -> Position:
    pieces = [0] * PIECE_TYPE_COUNT
    for square_index in range(SQUARE_COUNT):
        value = (
            packed[square_index // 2] >> (4 * (square_index % 2))
        ) & 0x0F
        if value > PIECE_TYPE_COUNT:
            raise TrainingDataError("invalid packed piece value")
        if value:
            pieces[value - 1] |= 1 << square_index
    position = Position(
        pieces,
        side,
        halfmove_clock,
        fullmove_number,
    )
    try:
        position.king_square(RED)
        position.king_square(BLACK)
    except ValueError as exc:
        raise TrainingDataError(str(exc)) from exc
    return position


def _encode_strings(strings: List[str]) -> bytes:
    chunks = [struct.pack("<I", len(strings))]
    for text in strings:
        encoded = text.encode("utf-8")
        if len(encoded) > MAX_STRING_BYTES:
            raise TrainingDataError("string is too long for the string table")
        chunks.append(struct.pack("<H", len(encoded)))
        chunks.append(encoded)
    return b"".join(chunks)


def _decode_strings(data: bytes) -> Tuple[str, ...]:
    if len(data) < 4:
        raise TrainingDataError("truncated string table")
    count = struct.unpack_from("<I", data, 0)[0]
    offset = 4
    strings = []
    for _ in range(count):
        if offset + 2 > len(data):
            raise TrainingDataError("truncated string length")
        length = struct.unpack_from("<H", data, offset)[0]
        offset += 2
        end = offset + length
        if end > len(data):
            raise TrainingDataError("truncated string value")
        try:
            strings.append(data[offset:end].decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise TrainingDataError("invalid UTF-8 in string table") from exc
        offset = end
    if offset != len(data):
        raise TrainingDataError("unexpected bytes after string table")
    return tuple(strings)


def write_training_data(
    path: Path,
    samples: Iterable[TrainingSample],
    metadata: dict,
) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(metadata)

    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=".{}.".format(path.name),
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    string_indices: Dict[str, int] = {}
    strings: List[str] = []
    digest = hashlib.sha256()
    record_count = 0
    try:
        with temporary_path.open("wb") as stream:
            stream.write(b"\0" * HEADER.size)
            for sample in samples:
                outcome = int(sample.outcome)
                if outcome not in (
                    OUTCOME_LOSS,
                    OUTCOME_DRAW,
                    OUTCOME_WIN,
                ):
                    raise TrainingDataError(
                        "sample outcome must be -1, 0, or 1"
                    )
                side = int(sample.position.side)
                if side not in (RED, BLACK):
                    raise TrainingDataError("invalid side to move")
                if not 0 <= sample.depth <= 255:
                    raise TrainingDataError("sample depth is out of range")
                if not 0 <= sample.sequence_index <= 65535:
                    raise TrainingDataError(
                        "sample sequence index is out of range"
                    )
                if not 0 <= sample.nodes <= (1 << 32) - 1:
                    raise TrainingDataError("sample node count is out of range")
                halfmove = sample.position.halfmove_clock
                fullmove = sample.position.fullmove_number
                if not 0 <= halfmove <= 65535:
                    raise TrainingDataError(
                        "halfmove clock is out of range"
                    )
                if not 0 <= fullmove <= (1 << 32) - 1:
                    raise TrainingDataError("fullmove number is out of range")
                if not (
                    0 <= sample.move_from < SQUARE_COUNT
                    and 0 <= sample.move_to < SQUARE_COUNT
                ):
                    raise TrainingDataError("sample move is out of range")
                for text in (sample.opening_id, sample.game_id):
                    if text not in string_indices:
                        string_indices[text] = len(strings)
                        strings.append(text)
                record = RECORD.pack(
                    _pack_board(sample.position),
                    side,
                    halfmove,
                    fullmove,
                    int(sample.search_score),
                    outcome,
                    int(sample.depth),
                    int(sample.move_from),
                    int(sample.move_to),
                    int(sample.sequence_index),
                    int(sample.nodes),
                    string_indices[sample.opening_id],
                    string_indices[sample.game_id],
                )
                stream.write(record)
                digest.update(record)
                record_count += 1

            metadata["samples"] = record_count
            metadata_bytes = json.dumps(
                metadata,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            if len(metadata_bytes) > (1 << 32) - 1:
                raise TrainingDataError("metadata is too large")
            string_bytes = _encode_strings(strings)
            stream.write(metadata_bytes)
            stream.write(string_bytes)
            stream.seek(0)
            stream.write(
                HEADER.pack(
                    MAGIC,
                    FORMAT_VERSION,
                    RECORD.size,
                    record_count,
                    len(metadata_bytes),
                    len(string_bytes),
                    digest.digest(),
                )
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return record_count


class TrainingDataReader:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        file_size = self.path.stat().st_size
        if file_size < HEADER.size:
            raise TrainingDataError("training file is shorter than its header")
        with self.path.open("rb") as stream:
            header = stream.read(HEADER.size)
            (
                magic,
                version,
                record_size,
                record_count,
                metadata_length,
                string_table_length,
                self.record_sha256,
            ) = HEADER.unpack(header)
            if magic != MAGIC:
                raise TrainingDataError("invalid training data magic")
            if version != FORMAT_VERSION:
                raise TrainingDataError(
                    "unsupported training data version {}".format(version)
                )
            if record_size != RECORD.size:
                raise TrainingDataError("unexpected training record size")
            expected_size = (
                HEADER.size
                + record_count * RECORD.size
                + metadata_length
                + string_table_length
            )
            if file_size != expected_size:
                raise TrainingDataError(
                    "training file size does not match its header"
                )
            stream.seek(HEADER.size + record_count * RECORD.size)
            metadata_bytes = stream.read(metadata_length)
            string_bytes = stream.read(string_table_length)
        try:
            metadata = json.loads(metadata_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TrainingDataError("invalid metadata JSON") from exc
        if not isinstance(metadata, dict):
            raise TrainingDataError("training metadata must be an object")
        self.metadata = metadata
        self.strings = _decode_strings(string_bytes)
        self.record_count = record_count
        self.record_size = record_size

    def verify_integrity(self) -> None:
        digest = hashlib.sha256()
        remaining = self.record_count * self.record_size
        with self.path.open("rb") as stream:
            stream.seek(HEADER.size)
            while remaining:
                chunk = stream.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise TrainingDataError("training records are truncated")
                digest.update(chunk)
                remaining -= len(chunk)
        if digest.digest() != self.record_sha256:
            raise TrainingDataError("training record checksum mismatch")

    def __iter__(self) -> Iterator[TrainingSample]:
        with self.path.open("rb") as stream:
            stream.seek(HEADER.size)
            for index in range(self.record_count):
                raw = stream.read(RECORD.size)
                if len(raw) != RECORD.size:
                    raise TrainingDataError(
                        "training record {} is truncated".format(index)
                    )
                (
                    packed_board,
                    side,
                    halfmove_clock,
                    fullmove_number,
                    search_score,
                    outcome,
                    depth,
                    move_from,
                    move_to,
                    sequence_index,
                    nodes,
                    opening_index,
                    game_index,
                ) = RECORD.unpack(raw)
                if outcome not in (
                    OUTCOME_LOSS,
                    OUTCOME_DRAW,
                    OUTCOME_WIN,
                ):
                    raise TrainingDataError("invalid sample outcome")
                if not (
                    0 <= move_from < SQUARE_COUNT
                    and 0 <= move_to < SQUARE_COUNT
                ):
                    raise TrainingDataError("invalid stored move")
                if opening_index >= len(self.strings):
                    raise TrainingDataError("invalid opening string index")
                if game_index >= len(self.strings):
                    raise TrainingDataError("invalid game string index")
                position = _unpack_position(
                    packed_board,
                    side,
                    halfmove_clock,
                    fullmove_number,
                )
                yield TrainingSample(
                    position,
                    outcome,
                    search_score,
                    depth,
                    nodes,
                    sequence_index,
                    move_from,
                    move_to,
                    self.strings[opening_index],
                    self.strings[game_index],
                )


def read_training_data(
    path: Path,
    verify: bool = True,
) -> TrainingDataset:
    reader = TrainingDataReader(path)
    if verify:
        reader.verify_integrity()
    return TrainingDataset(reader.metadata, tuple(reader))


def position_key(sample: TrainingSample) -> Tuple[Tuple[int, ...], int]:
    return tuple(sample.position.pieces), sample.position.side


def deduplicate_samples(
    samples: Iterable[TrainingSample],
) -> Iterator[TrainingSample]:
    seen = set()
    for sample in samples:
        key = position_key(sample)
        if key in seen:
            continue
        seen.add(key)
        yield sample


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write_dataset_manifest(
    data_path: Path,
    raw_sample_count: int,
    label_audit: Optional[dict] = None,
) -> Path:
    data_path = Path(data_path)
    reader = TrainingDataReader(data_path)
    file_size = data_path.stat().st_size
    record_count = reader.record_count
    manifest = {
        "manifest_version": 1,
        "data_file": data_path.name,
        "sha256": sha256_file(data_path),
        "file_bytes": file_size,
        "records": record_count,
        "raw_records_before_dedup": raw_sample_count,
        "removed_duplicates": max(raw_sample_count - record_count, 0),
        "average_bytes_per_record": (
            file_size / record_count if record_count else None
        ),
        "label_audit": label_audit,
        "generation": reader.metadata,
    }
    manifest_path = Path(str(data_path) + ".manifest.json")
    descriptor, temporary_name = tempfile.mkstemp(
        dir=manifest_path.parent,
        prefix=".{}.".format(manifest_path.name),
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(
                manifest,
                stream,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, manifest_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return manifest_path
