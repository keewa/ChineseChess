from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from chinese_chess.core.layout import RED
from chinese_chess.core.position import Position
from chinese_chess.endgame.xqf import parse_xqf, validate_game
from chinese_chess.paths import ENDGAME_CORPUS_DIR


DEFAULT_MANIFEST = ENDGAME_CORPUS_DIR / "book1-pawn.json"


@dataclass(frozen=True)
class SelectedMove:
    fen: str
    move: str


@dataclass(frozen=True)
class CorpusCase:
    number: int
    title: str
    file: str
    sha256: str
    book_result: str
    initial_fen: str
    mainline: Tuple[str, ...]
    move_tree_nodes: int
    selected_moves: Tuple[SelectedMove, ...] = ()


@dataclass(frozen=True)
class Corpus:
    identifier: str
    work: str
    edition: str
    chapter: str
    repository: str
    commit: str
    source_directory: str
    cases: Tuple[CorpusCase, ...]


def _text(mapping: dict, key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError("corpus field {!r} must be non-empty text".format(key))
    return value


def load_corpus(path: Path = DEFAULT_MANIFEST) -> Corpus:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("cannot read corpus manifest: {}".format(path)) from exc
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("corpus manifest must contain cases")
    cases = []
    for raw in raw_cases:
        if not isinstance(raw, dict):
            raise ValueError("corpus case must be an object")
        mainline = raw.get("mainline")
        if not isinstance(mainline, list) or not all(
            isinstance(move, str) for move in mainline
        ):
            raise ValueError("corpus mainline must be a list of moves")
        raw_selected = raw.get("selected_moves", [])
        if not isinstance(raw_selected, list):
            raise ValueError("corpus selected moves must be a list")
        selected = []
        for item in raw_selected:
            if not isinstance(item, dict):
                raise ValueError("corpus selected move must be an object")
            selected.append(
                SelectedMove(
                    _text(item, "fen"),
                    _text(item, "move"),
                )
            )
        cases.append(
            CorpusCase(
                number=int(raw["number"]),
                title=_text(raw, "title"),
                file=_text(raw, "file"),
                sha256=_text(raw, "sha256"),
                book_result=_text(raw, "book_result"),
                initial_fen=_text(raw, "initial_fen"),
                mainline=tuple(mainline),
                move_tree_nodes=int(raw["move_tree_nodes"]),
                selected_moves=tuple(selected),
            )
        )
    return Corpus(
        identifier=_text(payload, "id"),
        work=_text(payload, "work"),
        edition=_text(payload, "edition"),
        chapter=_text(payload, "chapter"),
        repository=_text(payload, "repository"),
        commit=_text(payload, "commit"),
        source_directory=_text(payload, "source_directory"),
        cases=tuple(cases),
    )


def load_all_corpora() -> Tuple[Corpus, ...]:
    return tuple(
        load_corpus(path)
        for path in sorted(ENDGAME_CORPUS_DIR.glob("*.json"))
    )


def validate_corpus(corpus: Corpus) -> Tuple[str, ...]:
    errors: List[str] = []
    numbers = [case.number for case in corpus.cases]
    expected_numbers = list(
        range(numbers[0], numbers[0] + len(numbers))
    )
    if numbers != expected_numbers:
        errors.append("cases are not numbered continuously")
    for field in ("file", "sha256", "initial_fen"):
        values = [getattr(case, field) for case in corpus.cases]
        if len(values) != len(set(values)):
            errors.append("duplicate {}".format(field))

    for case in corpus.cases:
        label = "case {}".format(case.number)
        if case.book_result not in ("red", "black", "draw"):
            errors.append("{} has invalid book result".format(label))
        try:
            position = Position.from_fen(case.initial_fen)
        except ValueError as exc:
            errors.append("{} has invalid initial FEN: {}".format(label, exc))
            continue
        if position.side != RED:
            errors.append("{} does not start with red to move".format(label))
        for selected in case.selected_moves:
            try:
                selected_position = Position.from_fen(selected.fen)
            except ValueError as exc:
                errors.append(
                    "{} has invalid selected-move FEN: {}".format(label, exc)
                )
                continue
            legal = {move.coordinate() for move in selected_position.legal_moves()}
            if selected.move not in legal:
                errors.append(
                    "{} selected move {} is illegal in {}".format(
                        label, selected.move, selected.fen
                    )
                )
        for index, coordinate in enumerate(case.mainline, 1):
            move = next(
                (
                    candidate
                    for candidate in position.legal_moves()
                    if candidate.coordinate() == coordinate
                ),
                None,
            )
            if move is None:
                errors.append(
                    "{} mainline ply {} ({}) is illegal".format(
                        label, index, coordinate
                    )
                )
                break
            position.push(move)
    return tuple(errors)


def compare_sources(corpus: Corpus, source_directory: Path) -> Tuple[str, ...]:
    errors: List[str] = []
    source_files = {
        path.name: path for path in source_directory.glob("*.XQF") if path.is_file()
    }
    manifest_files = {case.file for case in corpus.cases}
    for name in sorted(manifest_files - source_files.keys()):
        errors.append("missing source file: {}".format(name))
    for name in sorted(source_files.keys() - manifest_files):
        errors.append("unlisted source file: {}".format(name))

    for case in corpus.cases:
        path = source_files.get(case.file)
        if path is None:
            continue
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != case.sha256:
            errors.append("SHA-256 mismatch: {}".format(case.file))
            continue
        try:
            game = parse_xqf(raw)
        except ValueError as exc:
            errors.append("{}: {}".format(case.file, exc))
            continue
        if game.title != case.title:
            errors.append("title mismatch: {}".format(case.file))
        if game.result != case.book_result:
            errors.append("result mismatch: {}".format(case.file))
        if game.initial_fen != case.initial_fen:
            errors.append("initial position mismatch: {}".format(case.file))
        if game.mainline != case.mainline:
            errors.append("mainline mismatch: {}".format(case.file))
        if game.node_count != case.move_tree_nodes:
            errors.append("move tree node count mismatch: {}".format(case.file))
        for error in validate_game(game):
            errors.append("{}: {}".format(case.file, error))
    return tuple(errors)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="核对残局书谱用例")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="用例清单",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="同时对照原始 XQF 文件和校验值",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    corpus = load_corpus(args.manifest)
    errors = list(validate_corpus(corpus))
    if args.source_dir is not None:
        errors.extend(compare_sources(corpus, args.source_dir))
    print(
        "{} {} {}：{} 局，红胜 {}，和棋 {}，黑胜 {}".format(
            corpus.work,
            corpus.edition,
            corpus.chapter,
            len(corpus.cases),
            sum(case.book_result == "red" for case in corpus.cases),
            sum(case.book_result == "draw" for case in corpus.cases),
            sum(case.book_result == "black" for case in corpus.cases),
        )
    )
    for error in errors:
        print("错误：" + error)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
