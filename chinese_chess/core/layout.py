from __future__ import annotations

from typing import Iterable, List, NamedTuple, Sequence, Tuple

BOARD_WIDTH = 9
BOARD_HEIGHT = 10
SQUARE_COUNT = BOARD_WIDTH * BOARD_HEIGHT

RED = 0
BLACK = 1

KING = 0
ADVISOR = 1
ELEPHANT = 2
HORSE = 3
ROOK = 4
CANNON = 5
PAWN = 6
PIECES_PER_SIDE = 7
PIECE_TYPE_COUNT = PIECES_PER_SIDE * 2

FILE_NAMES = "abcdefghi"
PIECE_SYMBOLS = "KABNRCPkabnrcp"

CHAR_TO_PIECE = {}
for _index, _symbol in enumerate(PIECE_SYMBOLS):
    CHAR_TO_PIECE[_symbol] = _index
for _symbol, _index in (("E", ELEPHANT), ("e", PIECES_PER_SIDE + ELEPHANT)):
    CHAR_TO_PIECE[_symbol] = _index
for _symbol, _index in (("H", HORSE), ("h", PIECES_PER_SIDE + HORSE)):
    CHAR_TO_PIECE[_symbol] = _index

RED_PALACE = frozenset(
    (row, col)
    for row in range(3)
    for col in range(3, 6)
)
BLACK_PALACE = frozenset(
    (row, col)
    for row in range(7, 10)
    for col in range(3, 6)
)


class TargetWithBlocker(NamedTuple):
    target: int
    blocker: int


def square(file_index: int, row: int) -> int:
    return row * BOARD_WIDTH + file_index


def square_name(index: int) -> str:
    row, col = divmod(index, BOARD_WIDTH)
    return "{}{}".format(FILE_NAMES[col], row)


def parse_square(name: str) -> int:
    if (
        len(name) != 2
        or name[0] not in FILE_NAMES
        or name[1] not in "0123456789"
    ):
        raise ValueError("invalid square: {!r}".format(name))
    return square(FILE_NAMES.index(name[0]), int(name[1]))


def iter_bits(mask: int) -> Iterable[int]:
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _inside_palace(color: int, row: int, col: int) -> bool:
    palace = RED_PALACE if color == RED else BLACK_PALACE
    return (row, col) in palace


def _step_targets(
    color: int,
    offsets: Sequence[Tuple[int, int]],
    palace_only: bool,
) -> Tuple[int, ...]:
    result = []
    for index in range(SQUARE_COUNT):
        row, col = divmod(index, BOARD_WIDTH)
        mask = 0
        for row_delta, col_delta in offsets:
            target_row = row + row_delta
            target_col = col + col_delta
            if not (0 <= target_row < BOARD_HEIGHT and 0 <= target_col < BOARD_WIDTH):
                continue
            if palace_only and not _inside_palace(color, target_row, target_col):
                continue
            mask |= 1 << square(target_col, target_row)
        result.append(mask)
    return tuple(result)


def _build_king_targets() -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    return tuple(
        _step_targets(color, ((-1, 0), (1, 0), (0, -1), (0, 1)), True)
        for color in (RED, BLACK)
    )


def _build_advisor_targets() -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    return tuple(
        _step_targets(color, ((-1, -1), (-1, 1), (1, -1), (1, 1)), True)
        for color in (RED, BLACK)
    )


def _build_elephant_targets() -> Tuple[
    Tuple[Tuple[TargetWithBlocker, ...], ...],
    Tuple[Tuple[TargetWithBlocker, ...], ...],
]:
    by_color = []
    for color in (RED, BLACK):
        by_square = []
        for index in range(SQUARE_COUNT):
            row, col = divmod(index, BOARD_WIDTH)
            targets = []
            for row_delta, col_delta in (
                (-2, -2),
                (-2, 2),
                (2, -2),
                (2, 2),
            ):
                target_row = row + row_delta
                target_col = col + col_delta
                if not (0 <= target_row < BOARD_HEIGHT and 0 <= target_col < BOARD_WIDTH):
                    continue
                if color == RED and target_row > 4:
                    continue
                if color == BLACK and target_row < 5:
                    continue
                eye = square(col + col_delta // 2, row + row_delta // 2)
                targets.append(TargetWithBlocker(square(target_col, target_row), eye))
            by_square.append(tuple(targets))
        by_color.append(tuple(by_square))
    return by_color[RED], by_color[BLACK]


def _build_horse_targets() -> Tuple[
    Tuple[Tuple[TargetWithBlocker, ...], ...],
    Tuple[Tuple[TargetWithBlocker, ...], ...],
]:
    by_color = []
    offsets = (
        (-2, -1),
        (-2, 1),
        (-1, -2),
        (-1, 2),
        (1, -2),
        (1, 2),
        (2, -1),
        (2, 1),
    )
    for color in (RED, BLACK):
        by_square = []
        for index in range(SQUARE_COUNT):
            row, col = divmod(index, BOARD_WIDTH)
            targets = []
            for row_delta, col_delta in offsets:
                target_row = row + row_delta
                target_col = col + col_delta
                if not (0 <= target_row < BOARD_HEIGHT and 0 <= target_col < BOARD_WIDTH):
                    continue
                if abs(row_delta) == 2:
                    leg = square(col, row + row_delta // 2)
                else:
                    leg = square(col + col_delta // 2, row)
                targets.append(TargetWithBlocker(square(target_col, target_row), leg))
            by_square.append(tuple(targets))
        by_color.append(tuple(by_square))
    return by_color[RED], by_color[BLACK]


def _build_pawn_targets() -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    by_color = []
    for color in (RED, BLACK):
        by_square = []
        for index in range(SQUARE_COUNT):
            row, col = divmod(index, BOARD_WIDTH)
            mask = 0
            forward_row = row + 1 if color == RED else row - 1
            if 0 <= forward_row < BOARD_HEIGHT:
                mask |= 1 << square(col, forward_row)
            crossed_river = row >= 5 if color == RED else row <= 4
            if crossed_river:
                if col > 0:
                    mask |= 1 << square(col - 1, row)
                if col < BOARD_WIDTH - 1:
                    mask |= 1 << square(col + 1, row)
            by_square.append(mask)
        by_color.append(tuple(by_square))
    return by_color[RED], by_color[BLACK]


def _build_rays() -> Tuple[Tuple[Tuple[int, ...], ...], ...]:
    directions = ((-1, 0), (1, 0), (0, -1), (0, 1))
    by_square = []
    for index in range(SQUARE_COUNT):
        row, col = divmod(index, BOARD_WIDTH)
        square_rays = []
        for row_delta, col_delta in directions:
            ray = []
            target_row = row + row_delta
            target_col = col + col_delta
            while 0 <= target_row < BOARD_HEIGHT and 0 <= target_col < BOARD_WIDTH:
                ray.append(square(target_col, target_row))
                target_row += row_delta
                target_col += col_delta
            square_rays.append(tuple(ray))
        by_square.append(tuple(square_rays))
    return tuple(by_square)


def _reverse_simple_targets(
    targets_by_color: Tuple[Tuple[int, ...], Tuple[int, ...]],
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    reverse_by_color = []
    for targets in targets_by_color:
        reverse = [0] * SQUARE_COUNT
        for source, target_mask in enumerate(targets):
            for target in iter_bits(target_mask):
                reverse[target] |= 1 << source
        reverse_by_color.append(tuple(reverse))
    return reverse_by_color[RED], reverse_by_color[BLACK]


def _reverse_blocker_targets(
    targets_by_color: Tuple[
        Tuple[Tuple[TargetWithBlocker, ...], ...],
        Tuple[Tuple[TargetWithBlocker, ...], ...],
    ],
) -> Tuple[
    Tuple[Tuple[TargetWithBlocker, ...], ...],
    Tuple[Tuple[TargetWithBlocker, ...], ...],
]:
    reverse_by_color: List[List[List[TargetWithBlocker]]] = []
    for targets in targets_by_color:
        reverse = [[] for _ in range(SQUARE_COUNT)]
        for source, entries in enumerate(targets):
            for entry in entries:
                reverse[entry.target].append(
                    TargetWithBlocker(source, entry.blocker)
                )
        reverse_by_color.append([tuple(entries) for entries in reverse])
    return tuple(reverse_by_color[RED]), tuple(reverse_by_color[BLACK])


KING_TARGETS = _build_king_targets()
ADVISOR_TARGETS = _build_advisor_targets()
ELEPHANT_TARGETS = _build_elephant_targets()
HORSE_TARGETS = _build_horse_targets()
PAWN_TARGETS = _build_pawn_targets()
RAYS = _build_rays()

KING_ATTACKERS = _reverse_simple_targets(KING_TARGETS)
ADVISOR_ATTACKERS = _reverse_simple_targets(ADVISOR_TARGETS)
PAWN_ATTACKERS = _reverse_simple_targets(PAWN_TARGETS)
ELEPHANT_ATTACKERS = _reverse_blocker_targets(ELEPHANT_TARGETS)
HORSE_ATTACKERS = _reverse_blocker_targets(HORSE_TARGETS)
