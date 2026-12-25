from __future__ import annotations

from typing import List, NamedTuple, Optional, Sequence, Tuple

from chinese_chess.core.layout import (
    BLACK,
    BOARD_HEIGHT,
    BOARD_WIDTH,
    CANNON,
    HORSE,
    PAWN,
    PIECES_PER_SIDE,
    RED,
    ROOK,
    parse_square,
)
from chinese_chess.core.position import Move, Position

NUMERALS = ("", "一", "二", "三", "四", "五", "六", "七", "八", "九")
PIECE_NAMES = ("帅", "仕", "相", "马", "车", "炮", "兵")
BLACK_PIECE_NAMES = ("将", "士", "象", "马", "车", "炮", "卒")


class ChineseMove(NamedTuple):
    text: str
    side: int


def _piece_name(piece: int) -> str:
    color = piece // PIECES_PER_SIDE
    piece_type = piece % PIECES_PER_SIDE
    return (
        PIECE_NAMES[piece_type]
        if color == RED
        else BLACK_PIECE_NAMES[piece_type]
    )


def _position_number(col: int, side: int) -> str:
    number = 9 - col if side == RED else col + 1
    return _number(number, side)


def _number(number: int, side: int) -> str:
    return NUMERALS[number] if side == RED else str(number)


def _direction(side: int, from_row: int, to_row: int) -> str:
    forward = to_row > from_row if side == RED else to_row < from_row
    return "进" if forward else "退"


def _same_file_pieces(
    position: Position,
    piece: int,
    from_row: int,
    from_col: int,
) -> Tuple[int, int, int, int]:
    color = piece // PIECES_PER_SIDE
    piece_type = piece % PIECES_PER_SIDE
    base = color * PIECES_PER_SIDE
    mask = position.pieces[base + piece_type]
    before = 0
    after = 0
    for bit_index in range(from_row + 1, BOARD_HEIGHT):
        if mask & (1 << (bit_index * BOARD_WIDTH + from_col)):
            before += 1
    for bit_index in range(from_row):
        if mask & (1 << (bit_index * BOARD_WIDTH + from_col)):
            after += 1

    left = 0
    right = 0
    if piece_type == PAWN:
        for col in range(from_col - 1, -1, -1):
            count = sum(
                1
                for row in range(BOARD_HEIGHT)
                if mask & (1 << (row * BOARD_WIDTH + col))
            )
            if count > 1:
                left += count
                break
        for col in range(BOARD_WIDTH - 1, from_col, -1):
            count = sum(
                1
                for row in range(BOARD_HEIGHT)
                if mask & (1 << (row * BOARD_WIDTH + col))
            )
            if count > 1:
                right += count
                break
    return before, after, left, right


def _same_file_prefix(
    position: Position,
    piece: int,
    from_row: int,
    from_col: int,
) -> Optional[str]:
    color = piece // PIECES_PER_SIDE
    piece_type = piece % PIECES_PER_SIDE
    before, after, left, right = _same_file_pieces(
        position,
        piece,
        from_row,
        from_col,
    )
    if piece_type in (ROOK, CANNON, HORSE):
        if color == RED:
            if before:
                return "后"
            if after:
                return "前"
        else:
            if before:
                return "前"
            if after:
                return "后"
        return None

    if piece_type != PAWN:
        return None
    if before == 0 and after == 0:
        return None
    if before + after >= 3:
        number = before + 1 if color == RED else after + 1
        return _number(number, color)
    if left == 0 and right == 0:
        if before == 1 and after == 1:
            return "中"
        if after == 0:
            return "后" if color == RED else "前"
        if before == 0:
            return "前" if color == RED else "后"
        return None
    if left:
        number = before + left + 1 if color == RED else after + left + 1
    else:
        number = before + right + 1 if color == RED else after + 1
    return _number(number, color)


def _format_move(position: Position, move: Move) -> ChineseMove:
    from_row, from_col = divmod(move.from_square, BOARD_WIDTH)
    to_row, to_col = divmod(move.to_square, BOARD_WIDTH)
    side = move.piece // PIECES_PER_SIDE
    name = _piece_name(move.piece)
    prefix = _same_file_prefix(
        position,
        move.piece,
        from_row,
        from_col,
    )
    if prefix is not None:
        text = prefix + name
    else:
        text = name + _position_number(from_col, side)

    if from_row == to_row:
        text += "平" + _position_number(to_col, side)
    elif from_col == to_col:
        text += _direction(side, from_row, to_row)
        text += _number(abs(to_row - from_row), side)
    else:
        text += _direction(side, from_row, to_row)
        text += _position_number(to_col, side)
    return ChineseMove(text, side)


def translate_move(position: Position, coordinate: str) -> ChineseMove:
    try:
        from_square = parse_square(coordinate[:2])
        to_square = parse_square(coordinate[2:])
    except (ValueError, IndexError):
        return ChineseMove(coordinate, position.side)
    piece = position.piece_at(from_square)
    if piece is None:
        return ChineseMove(coordinate, position.side)
    return _format_move(position, Move(from_square, to_square, piece))


def translate_move_sequence(
    position: Position,
    moves: Sequence[str],
) -> Tuple[ChineseMove, ...]:
    working = Position.from_fen(position.fen())
    result: List[ChineseMove] = []
    for coordinate in moves:
        try:
            from_square = parse_square(coordinate[:2])
            to_square = parse_square(coordinate[2:])
        except (ValueError, IndexError):
            break
        piece = working.piece_at(from_square)
        if piece is None:
            break
        move = Move(from_square, to_square, piece)
        notation = _format_move(working, move)
        try:
            working.push(move)
        except ValueError:
            break
        result.append(notation)
    return tuple(result)
