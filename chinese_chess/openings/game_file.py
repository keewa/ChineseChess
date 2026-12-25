from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple, Tuple, Union

from chinese_chess.core.position import Move, Position, START_FEN


class Opening(NamedTuple):
    name: str
    moves: Tuple[str, ...]
    fen: str = START_FEN
    source: str = "builtin"
    reference: str = ""
    family: str = ""


PathLike = Union[str, Path]


def opening_position(opening: Opening) -> Position:
    position, _ = replay_opening(opening)
    return position


def _load_file(path: Path) -> Tuple[Opening, ...]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("openings") if isinstance(data, dict) else data
    if not isinstance(items, list) or not items:
        raise ValueError("openings file must contain a non-empty list")

    openings = []
    names = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("each opening must be an object")
        name = item.get("name")
        fen = item.get("fen", START_FEN)
        moves = item.get("moves", ())
        source = item.get("source", "file")
        reference = item.get("reference", "")
        family = item.get("family", "")
        if not isinstance(name, str) or not name:
            raise ValueError("each opening requires a non-empty name")
        if name in names:
            raise ValueError("duplicate opening name: {}".format(name))
        if not isinstance(fen, str):
            raise ValueError("opening FEN must be a string")
        if not isinstance(source, str) or not source:
            raise ValueError("opening source must be a non-empty string")
        if not isinstance(reference, str):
            raise ValueError("opening reference must be a string")
        if not isinstance(family, str):
            raise ValueError("opening family must be a string")
        if not isinstance(moves, list) or not all(
            isinstance(move, str) for move in moves
        ):
            raise ValueError("opening moves must be a list of strings")
        opening = Opening(name, tuple(moves), fen, source, reference, family)
        opening_position(opening)
        openings.append(opening)
        names.add(name)
    return tuple(openings)


def load_openings(path: PathLike) -> Tuple[Opening, ...]:
    source_path = Path(path)
    if source_path.is_dir():
        openings = []
        names = set()
        for child in sorted(source_path.glob("*.json")):
            for opening in _load_file(child):
                if opening.name in names:
                    raise ValueError(
                        "duplicate opening name: {}".format(opening.name)
                    )
                names.add(opening.name)
                openings.append(opening)
        if not openings:
            raise ValueError("openings directory contains no JSON files")
        return tuple(openings)
    return _load_file(source_path)


def load_single_opening(path: PathLike) -> Opening:
    source_path = Path(path)
    if source_path.is_dir():
        raise ValueError("请选择一个单局 JSON 文件")
    openings = _load_file(source_path)
    if len(openings) != 1:
        raise ValueError("文件中包含多个局面，请选择单局文件")
    return openings[0]


def replay_opening(opening: Opening) -> Tuple[Position, Tuple[Move, ...]]:
    position = Position.from_fen(opening.fen)
    moves = []
    for coordinate in opening.moves:
        move = next(
            (
                candidate
                for candidate in position.legal_moves()
                if candidate.coordinate() == coordinate
            ),
            None,
        )
        if move is None:
            raise ValueError(
                "illegal opening move {} in {}".format(
                    coordinate,
                    opening.name,
                )
            )
        moves.append(move)
        position.push(move)
    return position, tuple(moves)
