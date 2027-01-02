from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

from chinese_chess.core.layout import BOARD_HEIGHT, BOARD_WIDTH
from chinese_chess.core.position import Position


_RED_PIECE_CODES = (5, 4, 3, 2, 1, 2, 3, 4, 5, 6, 6, 7, 7, 7, 7, 7)
_BLACK_PIECE_CODES = (13, 12, 11, 10, 9, 10, 11, 12, 13, 14, 14, 15, 15, 15, 15, 15)
_PIECE_CHARS = {1: "K", 2: "A", 3: "B", 4: "N", 5: "R", 6: "C", 7: "P"}
_RESULT_NAMES = {1: "red", 2: "black", 3: "draw"}
_COPYRIGHT = "[(C) Copyright Mr. Dong Shiwei.]"


class XqfError(ValueError):
    pass


@dataclass(frozen=True)
class XqfNode:
    from_position: int
    to_position: int
    children: Tuple["XqfNode", ...] = ()

    @property
    def coordinate(self) -> str:
        return _position_name(self.from_position) + _position_name(self.to_position)


@dataclass(frozen=True)
class XqfGame:
    title: str
    result: Optional[str]
    initial_fen: str
    root: XqfNode

    @property
    def mainline(self) -> Tuple[str, ...]:
        moves: List[str] = []
        node = self.root
        while node.children:
            node = node.children[0]
            moves.append(node.coordinate)
        return tuple(moves)

    @property
    def node_count(self) -> int:
        return sum(1 for _ in _walk(self.root))


def _position_name(position: int) -> str:
    file_index, row = divmod(position, 10)
    if not 0 <= file_index < BOARD_WIDTH or not 0 <= row < BOARD_HEIGHT:
        raise XqfError("invalid XQF board position: {}".format(position))
    return "{}{}".format(chr(ord("a") + file_index), row)


def _decode_text(raw: bytes, offset: int, length: int) -> str:
    if length < 0 or offset + length > len(raw):
        raise XqfError("text field extends past end of file")
    try:
        return raw[offset : offset + length].decode("gb18030")
    except UnicodeDecodeError as exc:
        raise XqfError("invalid Chinese text in XQF header") from exc


class _Buffer:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.index = 0

    def has_more(self) -> bool:
        return self.index < len(self.data)

    def read(self, size: int) -> bytes:
        if size < 0:
            raise XqfError("negative read size")
        result = self.data[self.index : self.index + size]
        self.index += len(result)
        return result

    def read_u32(self) -> int:
        data = self.read(4)
        if len(data) != 4:
            raise XqfError("truncated integer in move data")
        return int.from_bytes(data, "little")


def _keys(raw: bytes) -> Tuple[int, int, int, bytes, int]:
    key_mask = raw[0x03]
    key_or_a = raw[0x08]
    key_or_b = raw[0x09]
    key_or_c = raw[0x0A]
    key_or_d = raw[0x0B]
    keys_sum = raw[0x0C]
    raw_key_xy = raw[0x0D]
    raw_key_xy_from = raw[0x0E]
    raw_key_xy_to = raw[0x0F]

    def derived(value: int, multiplier: int) -> int:
        folded = ((((value * value) * 3 + 9) * 3 + 8) * 2 + 1) * 3 + 8
        return (folded * multiplier) & 0xFF

    key_xy = derived(raw_key_xy, raw_key_xy)
    key_xy_from = derived(raw_key_xy_from, key_xy)
    key_xy_to = derived(raw_key_xy_to, key_xy_from)
    key_remark_size = ((keys_sum * 256 + raw_key_xy) % 32000) + 767

    key_bytes = (
        (keys_sum & key_mask) | key_or_a,
        (raw_key_xy & key_mask) | key_or_b,
        (raw_key_xy_from & key_mask) | key_or_c,
        (raw_key_xy_to & key_mask) | key_or_d,
    )
    stream_key = bytes(
        ord(_COPYRIGHT[index]) & key_bytes[index % 4] for index in range(32)
    )
    return key_xy, key_xy_from, key_xy_to, stream_key, key_remark_size


def _piece_positions(raw: bytes, version: int) -> List[int]:
    encrypted = raw[0x10:0x30]
    if version <= 0x0A:
        return list(encrypted)

    key_xy, _, _, _, _ = _keys(raw)
    shifted = [0] * 32
    for index, value in enumerate(encrypted):
        shifted[(key_xy + index + 1) & 0x1F] = value
    result = []
    for value in shifted:
        position = (value - key_xy) & 0xFF
        result.append(0xFF if position > 89 else position)
    return result


def _initial_fen(raw: bytes, version: int) -> str:
    positions = _piece_positions(raw, version)
    board: List[List[Optional[str]]] = [
        [None for _ in range(BOARD_WIDTH)] for _ in range(BOARD_HEIGHT)
    ]
    piece_codes = _RED_PIECE_CODES + _BLACK_PIECE_CODES
    for index, position in enumerate(positions):
        if position == 0xFF:
            continue
        file_index, row = divmod(position, 10)
        if not 0 <= file_index < BOARD_WIDTH or not 0 <= row < BOARD_HEIGHT:
            raise XqfError("invalid initial piece position: {}".format(position))
        if board[row][file_index] is not None:
            raise XqfError("two pieces occupy the same initial square")
        code = piece_codes[index]
        piece = _PIECE_CHARS[code] if index < 16 else _PIECE_CHARS[code - 8].lower()
        board[row][file_index] = piece

    ranks = []
    for row in range(BOARD_HEIGHT - 1, -1, -1):
        output = []
        empty = 0
        for piece in board[row]:
            if piece is None:
                empty += 1
                continue
            if empty:
                output.append(str(empty))
                empty = 0
            output.append(piece)
        if empty:
            output.append(str(empty))
        ranks.append("".join(output))
    side_flag = raw[0x32]
    if side_flag not in (0, 1):
        raise XqfError("invalid side-to-move flag: {}".format(side_flag))
    side = "w" if side_flag == 0 else "b"
    return "/".join(ranks) + " {} - - 0 1".format(side)


def _move_buffer(
    raw: bytes, version: int
) -> Tuple[_Buffer, Optional[Tuple[int, int, int, bytes, int]]]:
    move_data = raw[0x400:]
    if version <= 0x0A:
        return _Buffer(move_data), None
    keys = _keys(raw)
    stream_key = keys[3]
    decoded = bytes(
        (value - stream_key[(0x400 + index) % 32]) & 0xFF
        for index, value in enumerate(move_data)
    )
    return _Buffer(decoded), keys


def _read_remark(
    decoder: _Buffer,
    version: int,
    keys: Optional[Tuple[int, int, int, bytes, int]],
) -> None:
    header = decoder.read(4)
    if len(header) != 4:
        raise XqfError("truncated root move record")
    remark_size = 0
    if version <= 0x0A:
        remark_size = decoder.read_u32()
    elif header[2] & 0x20:
        remark_size = decoder.read_u32() - (keys[4] if keys else 0)
    if remark_size:
        if remark_size < 0 or len(decoder.read(remark_size)) != remark_size:
            raise XqfError("invalid root annotation size")


def _read_steps(
    decoder: _Buffer,
    version: int,
    keys: Optional[Tuple[int, int, int, bytes, int]],
) -> Tuple[XqfNode, ...]:
    nodes: List[XqfNode] = []
    while decoder.has_more():
        header = bytearray(decoder.read(4))
        if len(header) != 4:
            raise XqfError("truncated move record")
        if version <= 0x0A:
            has_next = bool(header[2] & 0xF0)
            has_variation = bool(header[2] & 0x0F)
            remark_size = decoder.read_u32()
        else:
            flags = header[2] & 0xE0
            has_next = bool(flags & 0x80)
            has_variation = bool(flags & 0x40)
            if flags & 0x20:
                remark_size = decoder.read_u32() - (keys[4] if keys else 0)
            else:
                remark_size = 0
        if remark_size:
            if remark_size < 0:
                raise XqfError("invalid move annotation size")
            if len(decoder.read(remark_size)) != remark_size:
                raise XqfError("truncated move annotation")

        key_xy_from = keys[1] if keys else 0
        key_xy_to = keys[2] if keys else 0
        from_position = (header[0] - 0x18 - key_xy_from) & 0xFF
        to_position = (header[1] - 0x20 - key_xy_to) & 0xFF
        _position_name(from_position)
        _position_name(to_position)

        children: Tuple[XqfNode, ...] = ()
        if has_next:
            children = _read_steps(decoder, version, keys)
        nodes.append(XqfNode(from_position, to_position, children))
        if not has_variation:
            break
    return tuple(nodes)


def parse_xqf(raw: bytes) -> XqfGame:
    if len(raw) < 0x400 or raw[:2] != b"XQ":
        raise XqfError("not an XQF file")
    version = raw[2]
    result = _RESULT_NAMES.get(raw[0x33])
    title_length = raw[0x50]
    if title_length > 63:
        raise XqfError("invalid title length")
    title = _decode_text(raw, 0x51, title_length)

    decoder, keys = _move_buffer(raw, version)
    _read_remark(decoder, version, keys)
    children = _read_steps(decoder, version, keys) if decoder.has_more() else ()
    root = XqfNode(0, 0, children)
    return XqfGame(title, result, _initial_fen(raw, version), root)


def _walk(node: XqfNode) -> Iterator[XqfNode]:
    for child in node.children:
        yield child
        yield from _walk(child)


def validate_game(game: XqfGame) -> Tuple[str, ...]:
    errors: List[str] = []

    def visit(position: Position, node: XqfNode, path: str) -> None:
        legal = {move.coordinate(): move for move in position.legal_moves()}
        for index, child in enumerate(node.children):
            child_path = "{}/{}".format(path, index)
            move = legal.get(child.coordinate)
            if move is None:
                errors.append(
                    "{} {} is illegal in {}".format(
                        child_path, child.coordinate, position.fen()
                    )
                )
                continue
            next_position = Position.from_fen(position.fen())
            next_position.push(move)
            visit(next_position, child, child_path)

    visit(Position.from_fen(game.initial_fen), game.root, "")
    return tuple(errors)
