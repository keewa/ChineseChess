from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from chinese_chess.core.position import Position
from chinese_chess.endgame.xqf import XqfGame, parse_xqf, validate_game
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
    guide_mainline: bool = False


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
    partial_source: bool = False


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
        guide_mainline = raw.get("guide_mainline", False)
        if not isinstance(guide_mainline, bool):
            raise ValueError("corpus guide_mainline must be true or false")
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
                guide_mainline=guide_mainline,
            )
        )
    partial_source = payload.get("partial_source", False)
    if not isinstance(partial_source, bool):
        raise ValueError("corpus partial_source must be true or false")
    return Corpus(
        identifier=_text(payload, "id"),
        work=_text(payload, "work"),
        edition=_text(payload, "edition"),
        chapter=_text(payload, "chapter"),
        repository=_text(payload, "repository"),
        commit=_text(payload, "commit"),
        source_directory=_text(payload, "source_directory"),
        cases=tuple(cases),
        partial_source=partial_source,
    )


def load_all_corpora() -> Tuple[Corpus, ...]:
    return tuple(
        load_corpus(path)
        for path in sorted(ENDGAME_CORPUS_DIR.glob("*.json"))
    )


def _case_number(filename: str) -> int:
    match = re.match(r"^第(\d+)局", filename)
    if match is None:
        raise ValueError("不能从文件名确定局号：{}".format(filename))
    return int(match.group(1))


def _natural_filename_key(filename: str) -> Tuple[str, ...]:
    parts = re.split(r"(\d+)", filename)
    return tuple(
        "{:08d}".format(int(part)) if part.isdigit() else part
        for part in parts
    )


def _source_side(game: XqfGame) -> str:
    side = game.initial_fen.split()[1]
    if side not in ("w", "b"):
        raise ValueError("原谱初始行棋方无效：{}".format(side))
    return side


def _source_result(game: XqfGame) -> Optional[str]:
    if game.result is not None:
        return game.result
    if any(marker in game.title for marker in ("和", "负", "难胜", "黑胜")):
        return None
    if "胜" in game.title:
        return "red" if _source_side(game) == "w" else "black"
    return None


def build_corpus(
    source_directory: Path,
    *,
    identifier: str,
    work: str,
    edition: str,
    chapter: str,
    repository: str,
    commit: str,
    source_path: Optional[str] = None,
    numbering: str = "filename",
    limit: Optional[int] = None,
    exclude: Sequence[str] = (),
) -> Corpus:
    if numbering not in ("filename", "order"):
        raise ValueError("不支持的编号方式：{}".format(numbering))
    if limit is not None and limit < 1:
        raise ValueError("截取局数必须为正整数")
    all_files = [
        path
        for path in source_directory.glob("*.XQF")
        if path.is_file()
    ]
    if not all_files:
        raise ValueError("原谱目录中没有 XQF 文件：{}".format(source_directory))
    excluded = set(exclude)
    missing_excluded = sorted(excluded - {path.name for path in all_files})
    if missing_excluded:
        raise ValueError(
            "要排除的原谱文件不存在：{}".format("、".join(missing_excluded))
        )
    if excluded:
        all_files = [path for path in all_files if path.name not in excluded]
    if numbering == "filename":
        files = sorted(all_files, key=lambda path: _case_number(path.name))
    else:
        files = sorted(
            all_files,
            key=lambda path: _natural_filename_key(path.name),
        )
    partial_source = bool(excluded)
    if limit is not None and limit < len(files):
        files = files[:limit]
        partial_source = True
    cases = []
    numbers = set()
    for index, path in enumerate(files, 1):
        number = _case_number(path.name) if numbering == "filename" else index
        if number in numbers:
            raise ValueError("原谱目录中存在重复局号：{}".format(number))
        numbers.add(number)
        raw = path.read_bytes()
        game = parse_xqf(raw)
        errors = validate_game(game)
        if errors:
            raise ValueError(
                "{}：{}".format(path.name, "；".join(errors))
            )
        book_result = _source_result(game)
        if book_result not in ("red", "black", "draw"):
            raise ValueError("{} 缺少有效谱载结果".format(path.name))
        cases.append(
            CorpusCase(
                number=number,
                title=game.title,
                file=path.name,
                sha256=hashlib.sha256(raw).hexdigest(),
                book_result=book_result,
                initial_fen=game.initial_fen,
                mainline=game.mainline,
                move_tree_nodes=game.node_count,
            )
        )
    corpus = Corpus(
        identifier=identifier,
        work=work,
        edition=edition,
        chapter=chapter,
        repository=repository,
        commit=commit,
        source_directory=source_path or source_directory.as_posix(),
        cases=tuple(cases),
        partial_source=partial_source,
    )
    errors = validate_corpus(corpus)
    if errors:
        raise ValueError("；".join(errors))
    return corpus


def write_corpus(corpus: Corpus, path: Path) -> None:
    cases = []
    for case in corpus.cases:
        raw = {
            "number": case.number,
            "title": case.title,
            "file": case.file,
            "sha256": case.sha256,
            "book_result": case.book_result,
            "initial_fen": case.initial_fen,
            "mainline": list(case.mainline),
            "move_tree_nodes": case.move_tree_nodes,
        }
        if case.selected_moves:
            raw["selected_moves"] = [
                {"fen": item.fen, "move": item.move}
                for item in case.selected_moves
            ]
        if case.guide_mainline:
            raw["guide_mainline"] = True
        cases.append(raw)
    payload = {
        "id": corpus.identifier,
        "work": corpus.work,
        "edition": corpus.edition,
        "chapter": corpus.chapter,
        "repository": corpus.repository,
        "commit": corpus.commit,
        "source_directory": corpus.source_directory,
        "cases": cases,
    }
    if corpus.partial_source:
        payload["partial_source"] = True
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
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
    if not corpus.partial_source:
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
        if _source_result(game) != case.book_result:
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
    parser = argparse.ArgumentParser(description="核对或从原谱生成残局书谱清单")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="用例清单",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="原始 XQF 目录；核对时比对校验值，生成时作为输入",
    )
    parser.add_argument(
        "--write-manifest",
        type=Path,
        help="从 --source-dir 生成清单并写入此路径",
    )
    parser.add_argument("--id", dest="identifier", help="清单标识")
    parser.add_argument("--work", help="书名")
    parser.add_argument("--edition", help="版本或集数")
    parser.add_argument("--chapter", help="章节名")
    parser.add_argument("--repository", help="原谱仓库地址")
    parser.add_argument("--commit", help="固定原谱提交")
    parser.add_argument(
        "--source-path",
        help="写入清单的来源目录标识，默认使用 --source-dir",
    )
    parser.add_argument(
        "--numbering",
        choices=("filename", "order"),
        default="filename",
        help="局号来源：filename 从文件名解析，order 按文件名排序后连续编号",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="只收录排序后的前 N 局，用于书内选定章节或实战部分",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="排除指定原谱文件名，可重复指定；用于重复录入或校验失败的个别文件",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.write_manifest is not None:
        required = (
            ("--source-dir", args.source_dir),
            ("--id", args.identifier),
            ("--work", args.work),
            ("--edition", args.edition),
            ("--chapter", args.chapter),
            ("--repository", args.repository),
            ("--commit", args.commit),
        )
        missing = [flag for flag, value in required if not value]
        if missing:
            parser.error(
                "生成清单缺少参数：" + " ".join(missing)
            )
        try:
            corpus = build_corpus(
                args.source_dir,
                identifier=args.identifier,
                work=args.work,
                edition=args.edition,
                chapter=args.chapter,
                repository=args.repository,
                commit=args.commit,
                source_path=args.source_path,
                numbering=args.numbering,
                limit=args.limit,
                exclude=args.exclude,
            )
        except (OSError, ValueError) as exc:
            print("错误：{}".format(exc))
            return 1
        write_corpus(corpus, args.write_manifest)
        print(
            "{} {} {}：{} 局 -> {}".format(
                corpus.work,
                corpus.edition,
                corpus.chapter,
                len(corpus.cases),
                args.write_manifest,
            )
        )
        return 0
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
