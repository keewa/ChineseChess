from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

from chinese_chess.core.layout import parse_square
from chinese_chess.core.notation import translate_move
from chinese_chess.core.position import Move, Position


class StudyDataError(ValueError):
    """A study file cannot be shown as a verified move tree."""


@dataclass(frozen=True)
class StudyComment:
    attribution: str
    text: str


@dataclass(frozen=True)
class StudyEdition:
    work: str
    version: str
    note: str


@dataclass(frozen=True)
class StudyNode:
    id: str
    parent_id: Optional[str]
    move: Optional[Move]
    coordinate: Optional[str]
    notation: Optional[str]
    fen: str
    depth: int
    child_ids: Tuple[str, ...]
    comment: Optional[StudyComment]


@dataclass(frozen=True)
class StudyGame:
    id: str
    title: str
    edition: StudyEdition
    claimed_result: str
    result_source: str
    root_id: str
    nodes: Mapping[str, StudyNode]
    node_order: Tuple[str, ...]


def _required_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise StudyDataError("{} 必须是非空文字".format(field))
    return value.strip()


def _parse_comment(raw: object, node_id: str) -> Optional[StudyComment]:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise StudyDataError("{} 的评注格式不正确".format(node_id))
    return StudyComment(
        _required_text(raw.get("attribution"), "{} 的评注出处".format(node_id)),
        _required_text(raw.get("text"), "{} 的评注正文".format(node_id)),
    )


def _parse_move(position: Position, coordinate: str) -> Tuple[Move, str]:
    if len(coordinate) != 4:
        raise StudyDataError("着法坐标长度不正确：{}".format(coordinate))
    try:
        from_square = parse_square(coordinate[:2])
        to_square = parse_square(coordinate[2:])
    except ValueError as exc:
        raise StudyDataError("着法坐标不正确：{}".format(coordinate)) from exc
    legal = {
        (move.from_square, move.to_square)
        for move in position.legal_moves()
    }
    if (from_square, to_square) not in legal:
        raise StudyDataError("当前局面不能走：{}".format(coordinate))
    piece = position.piece_at(from_square)
    if piece is None:
        raise StudyDataError("着法起点没有棋子：{}".format(coordinate))
    move = Move(from_square, to_square, piece)
    notation = translate_move(position, coordinate).text
    return move, notation


def parse_study(raw: object) -> StudyGame:
    if not isinstance(raw, dict):
        raise StudyDataError("排局文件顶层必须是对象")
    if raw.get("schema") != 1:
        raise StudyDataError("不支持的排局数据版本")
    game_id = _required_text(raw.get("id"), "排局标识")
    title = _required_text(raw.get("title"), "局名")
    result = _required_text(raw.get("claimed_result"), "谱载结论")
    if result not in ("和", "红胜", "黑胜"):
        raise StudyDataError("谱载结论只能是和、红胜或黑胜")
    result_source = _required_text(raw.get("result_source"), "结论出处")
    edition_raw = raw.get("edition")
    if not isinstance(edition_raw, dict):
        raise StudyDataError("出处和版本格式不正确")
    edition = StudyEdition(
        _required_text(edition_raw.get("work"), "谱名"),
        _required_text(edition_raw.get("version"), "版本"),
        _required_text(edition_raw.get("note"), "底本说明"),
    )
    initial_fen = _required_text(raw.get("initial_fen"), "初始局面")
    try:
        root_position = Position.from_fen(initial_fen)
    except ValueError as exc:
        raise StudyDataError("初始局面不合法：{}".format(exc)) from exc
    raw_nodes = raw.get("nodes")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise StudyDataError("着法树不能为空")

    records: Dict[str, dict] = {}
    order: List[str] = []
    for raw_node in raw_nodes:
        if not isinstance(raw_node, dict):
            raise StudyDataError("着法节点格式不正确")
        node_id = _required_text(raw_node.get("id"), "节点标识")
        if node_id in records:
            raise StudyDataError("节点标识重复：{}".format(node_id))
        parent = raw_node.get("parent")
        if parent is not None and (not isinstance(parent, str) or not parent):
            raise StudyDataError("{} 的父节点不正确".format(node_id))
        records[node_id] = raw_node
        order.append(node_id)

    roots = [node_id for node_id in order if records[node_id].get("parent") is None]
    if len(roots) != 1:
        raise StudyDataError("着法树必须只有一个初始节点")
    root_id = roots[0]
    if records[root_id].get("move") is not None:
        raise StudyDataError("初始节点不能带有着法")

    children: Dict[str, List[str]] = {node_id: [] for node_id in order}
    for node_id in order:
        parent = records[node_id].get("parent")
        if parent is None:
            continue
        if parent not in records:
            raise StudyDataError("{} 引用了不存在的父节点".format(node_id))
        if parent == node_id:
            raise StudyDataError("{} 不能引用自身".format(node_id))
        children[parent].append(node_id)

    built: Dict[str, StudyNode] = {}
    pending: List[Tuple[str, Optional[str], Position, int]] = [
        (root_id, None, root_position, 0)
    ]
    while pending:
        node_id, parent_id, position, depth = pending.pop(0)
        if node_id in built:
            raise StudyDataError("着法树中存在环")
        raw_node = records[node_id]
        move: Optional[Move] = None
        coordinate: Optional[str] = None
        notation: Optional[str] = None
        node_position = Position.from_fen(position.fen())
        if parent_id is not None:
            coordinate = _required_text(
                raw_node.get("move"),
                "{} 的着法".format(node_id),
            )
            try:
                move, notation = _parse_move(node_position, coordinate)
                node_position.push(move)
            except (StudyDataError, ValueError) as exc:
                raise StudyDataError("{}：{}".format(node_id, exc)) from exc
        built[node_id] = StudyNode(
            id=node_id,
            parent_id=parent_id,
            move=move,
            coordinate=coordinate,
            notation=notation,
            fen=node_position.fen(),
            depth=depth,
            child_ids=tuple(children[node_id]),
            comment=_parse_comment(raw_node.get("comment"), node_id),
        )
        if parent_id is not None:
            sibling_moves = {
                records[child].get("move")
                for child in children[parent_id]
            }
            if len(sibling_moves) != len(children[parent_id]):
                raise StudyDataError("{} 下存在重复着法".format(parent_id))
        for child in children[node_id]:
            pending.append(
                (child, node_id, Position.from_fen(node_position.fen()), depth + 1)
            )
    if len(built) != len(order):
        raise StudyDataError("着法树含有无法从初始局面到达的节点")

    return StudyGame(
        id=game_id,
        title=title,
        edition=edition,
        claimed_result=result,
        result_source=result_source,
        root_id=root_id,
        nodes=built,
        node_order=tuple(order),
    )


def load_bundled_study(game_id: str = "qixing") -> StudyGame:
    if not game_id or not game_id.replace("_", "").replace("-", "").isalnum():
        raise StudyDataError("排局标识不正确")
    resource = resources.files(__package__).joinpath("data", game_id + ".json")
    try:
        raw = json.loads(resource.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StudyDataError("无法读取排局数据：{}".format(exc)) from exc
    return parse_study(raw)
