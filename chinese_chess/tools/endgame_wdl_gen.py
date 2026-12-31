from __future__ import annotations

import argparse
import struct
import zlib
from collections import Counter, deque
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from chinese_chess.core import layout as L
from chinese_chess.core.position import Position
from chinese_chess.endgame.tablebase import (
    ADVISOR_PAIRS,
    ADVISOR_SQUARES,
    BLACK_KING_SQUARES,
    DRAW,
    PAYLOAD_BYTES,
    PAWN_SQUARES,
    RED_KING_SQUARES,
    STATE_COUNT,
    TABLE_HEADER,
    TABLE_MAGIC,
    TABLE_PATH,
    TWO_ADVISOR_PAYLOAD_BYTES,
    TWO_ADVISOR_STATE_COUNT,
    TWO_ADVISOR_TABLE_PATH,
    ATTACKER_WIN,
    encode_state,
    encode_two_advisor_state,
)

State = Tuple[int, int, Tuple[int, ...], Optional[int], int]


def _coords(square: int) -> Tuple[int, int]:
    return square % 9, square // 9


def _advisor_moves() -> Dict[int, List[int]]:
    moves = {}
    for advisor in ADVISOR_SQUARES:
        ac, ar = _coords(advisor)
        moves[advisor] = [
            other
            for other in ADVISOR_SQUARES
            if abs(ac - _coords(other)[0]) == 1
            and abs(ar - _coords(other)[1]) == 1
        ]
    return moves


_ADVISOR_MOVES = _advisor_moves()


def _kings_face(
    rk: int,
    bk: int,
    advisors: Tuple[int, ...],
    bp: Optional[int],
) -> bool:
    rc, rr = _coords(rk)
    bc, br = _coords(bk)
    if rc != bc:
        return False
    low, high = sorted((rr, br))
    for square in (*advisors, bp):
        if square is not None:
            c, r = _coords(square)
            if c == rc and low < r < high:
                return False
    return True


def _pawn_attacks(bp: Optional[int], target: int) -> bool:
    if bp is None:
        return False
    c, r = _coords(bp)
    tc, tr = _coords(target)
    if tr == r + 1 and tc == c:
        return True
    if r >= 5 and tr == r and abs(tc - c) == 1:
        return True
    return False


def _state_legal(
    rk: int,
    bk: int,
    advisors: Tuple[int, ...],
    bp: Optional[int],
    side: int,
) -> bool:
    if rk == bk:
        return False
    if len(set(advisors)) != len(advisors):
        return False
    occupied = (rk, bk, *advisors)
    if bp is not None and bp in occupied:
        return False
    if len(set(occupied)) != len(occupied):
        return False
    if _kings_face(rk, bk, advisors, bp):
        return False
    if side == 0 and _pawn_attacks(bp, bk):
        return False
    return True


def _moves(state: State) -> List[State]:
    rk, bk, advisors, bp, side = state
    out: List[State] = []
    if side == 0:
        rc, rr = _coords(rk)
        for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nc, nr = rc + dc, rr + dr
            if 3 <= nc <= 5 and 0 <= nr <= 2:
                target = nr * 9 + nc
                if target == bp or target in advisors:
                    continue
                if not _kings_face(target, bk, advisors, bp):
                    out.append((target, bk, advisors, bp, 1))
        if bp is not None:
            pc, pr = _coords(bp)
            candidates = []
            if pr < 9:
                candidates.append((pc, pr + 1))
            if pr >= 5:
                candidates.extend(((pc - 1, pr), (pc + 1, pr)))
            for nc, nr in candidates:
                if not (0 <= nc < 9 and 0 <= nr < 10):
                    continue
                target = nr * 9 + nc
                if target in (bk, rk, bp):
                    continue
                if target in advisors:
                    rest = tuple(square for square in advisors if square != target)
                    if _kings_face(rk, bk, rest, target):
                        continue
                    out.append((rk, bk, rest, target, 1))
                else:
                    if _kings_face(rk, bk, advisors, target):
                        continue
                    out.append((rk, bk, advisors, target, 1))
    else:
        bc, br = _coords(bk)
        for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nc, nr = bc + dc, br + dr
            if not (3 <= nc <= 5 and 7 <= nr <= 9):
                continue
            target = nr * 9 + nc
            if target in advisors:
                continue
            if target == bp:
                if _kings_face(rk, target, advisors, None):
                    continue
                out.append((rk, target, advisors, None, 0))
            else:
                if _pawn_attacks(bp, target) or _kings_face(
                    rk, target, advisors, bp
                ):
                    continue
                out.append((rk, target, advisors, bp, 0))
        for adv in advisors:
            for target in _ADVISOR_MOVES[adv]:
                if target in advisors or target == bk:
                    continue
                rest = tuple(square for square in advisors if square != adv) + (target,)
                rest = tuple(sorted(rest))
                eaten_pawn = None if target == bp else bp
                if _pawn_attacks(eaten_pawn, bk):
                    continue
                if _kings_face(rk, bk, rest, eaten_pawn):
                    continue
                out.append((rk, bk, rest, eaten_pawn, 0))
    return list(dict.fromkeys(out))


def build_states(max_advisors: int) -> List[State]:
    states: List[State] = []
    advisor_sets = [
        tuple(sorted(combination))
        for count in range(max_advisors + 1)
        for combination in combinations(ADVISOR_SQUARES, count)
    ]
    for advisors in advisor_sets:
        for rk in RED_KING_SQUARES:
            for bk in BLACK_KING_SQUARES:
                for bp in (None,) + PAWN_SQUARES:
                    for side in (0, 1):
                        if _state_legal(rk, bk, advisors, bp, side):
                            states.append((rk, bk, advisors, bp, side))
    return states


def solve(max_advisors: int) -> Tuple[List[State], List[Optional[int]]]:
    """Return legal states and their WDL value from the attacker's view.

    Values are 1 for an attacker win, 0 for a draw and -1 for a defender win.
    """
    states = build_states(max_advisors)
    index = {state: i for i, state in enumerate(states)}
    successors: List[List[int]] = []
    predecessors: List[List[int]] = [[] for _ in states]
    for i, state in enumerate(states):
        targets = _moves(state)
        successors.append([index[target] for target in targets])
        for target in targets:
            predecessors[index[target]].append(i)
    values: List[Optional[int]] = [None] * len(states)
    remaining = [len(targets) for targets in successors]
    queue: deque = deque()
    for i, state in enumerate(states):
        if remaining[i] == 0:
            values[i] = 1 if state[4] == 1 else -1
            queue.append(i)
    while queue:
        child = queue.popleft()
        child_value = values[child]
        for parent in predecessors[child]:
            if values[parent] is not None:
                continue
            mover = states[parent][4]
            mover_wins = (mover == 0 and child_value == 1) or (
                mover == 1 and child_value == -1
            )
            if mover_wins:
                values[parent] = 1 if mover == 0 else -1
                queue.append(parent)
            else:
                remaining[parent] -= 1
                if remaining[parent] == 0:
                    values[parent] = -1 if mover == 0 else 1
                    queue.append(parent)
    return states, values


def _pack(
    states: Sequence[State],
    values: Sequence[Optional[int]],
    table: str,
) -> bytes:
    if table == "single_advisor":
        size = PAYLOAD_BYTES
        encode = lambda state: encode_state(
            state[0], state[1], state[2][0] if state[2] else None, state[3], state[4]
        )
        include = lambda state: True
        count = STATE_COUNT
    elif table == "two_advisors":
        size = TWO_ADVISOR_PAYLOAD_BYTES
        encode = lambda state: encode_two_advisor_state(
            state[0], state[1], state[2], state[3], state[4]
        )
        include = lambda state: len(state[2]) == 2
        count = TWO_ADVISOR_STATE_COUNT
    else:
        raise ValueError("unknown table: " + table)
    packed = bytearray(size)
    for state, value in zip(states, values):
        if value != 1 or not include(state):
            continue
        index = encode(state)
        assert index is not None
        packed[index >> 2] |= 1 << ((index & 3) * 2)
    payload = bytes(packed)
    checksum = zlib.crc32(payload) & 0xFFFFFFFF
    return TABLE_HEADER.pack(TABLE_MAGIC, count, checksum) + payload


def build_table(table: str = "single_advisor") -> bytes:
    states, values = solve(1 if table == "single_advisor" else 2)
    return _pack(states, values, table)


def _state_fen(state: State) -> str:
    rk, bk, advisors, bp, side = state
    board = [["."] * 9 for _ in range(10)]

    def put(square: int, char: str) -> None:
        col, row = _coords(square)
        board[9 - row][col] = char

    put(rk, "K")
    put(bk, "k")
    for advisor in advisors:
        put(advisor, "a")
    if bp is not None:
        put(bp, "P")
    rows = []
    for row in board:
        text = ""
        empty = 0
        for char in row:
            if char == ".":
                empty += 1
            else:
                if empty:
                    text += str(empty)
                    empty = 0
                text += char
        if empty:
            text += str(empty)
        rows.append(text)
    return "/".join(rows) + (" w - - 0 1" if side == 0 else " b - - 0 1")


def _position_state(position: Position) -> State:
    def first(mask: int) -> int:
        return (mask & -mask).bit_length() - 1

    def squares(mask: int) -> List[int]:
        out = []
        while mask:
            low = mask & -mask
            out.append(low.bit_length() - 1)
            mask ^= low
        return out

    rk = first(position.pieces[L.RED * L.PIECES_PER_SIDE + L.KING])
    bk = first(position.pieces[L.BLACK * L.PIECES_PER_SIDE + L.KING])
    advisors = tuple(squares(position.pieces[L.BLACK * L.PIECES_PER_SIDE + L.ADVISOR]))
    pawns = squares(position.pieces[L.RED * L.PIECES_PER_SIDE + L.PAWN])
    bp = pawns[0] if pawns else None
    side = 0 if position.side == L.RED else 1
    return (rk, bk, advisors, bp, side)


def verify_move_graph(max_advisors: int) -> int:
    """Compare every generated state's moves against the project's legal moves."""
    mismatches = 0
    for state in build_states(max_advisors):
        position = Position.from_fen(_state_fen(state))
        expected = set()
        for move in position.legal_moves():
            child = Position.from_fen(position.fen())
            child.push(move)
            expected.add(_position_state(child))
        actual = set(_moves(state))
        if expected != actual:
            mismatches += 1
            if mismatches <= 5:
                print("mismatch", _state_fen(state), "expected", expected - actual, "actual", actual - expected)
    return mismatches


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the single pawn vs 1 or 2 advisors WDL tables"
    )
    parser.add_argument(
        "--table",
        choices=("single_advisor", "two_advisors", "all"),
        default="all",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--summary",
        action="store_true",
        help="print state and outcome counts",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="compare the generated move graph with Position.legal_moves()",
    )
    args = parser.parse_args(argv)
    tables = ("single_advisor", "two_advisors") if args.table == "all" else (args.table,)
    paths = {"single_advisor": TABLE_PATH, "two_advisors": TWO_ADVISOR_TABLE_PATH}
    if args.verify:
        for max_advisors in (1, 2):
            mismatches = verify_move_graph(max_advisors)
            print("move graph max_advisors", max_advisors, "mismatches", mismatches)
            if mismatches:
                return 1
    for table in tables:
        states, values = solve(1 if table == "single_advisor" else 2)
        data = _pack(states, values, table)
        output = Path(args.output) if args.output else paths[table]
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(data)
        if args.summary:
            counts = Counter()
            for state, value in zip(states, values):
                if len(state[2]) == (1 if table == "single_advisor" else 2) and state[3] is not None:
                    label = "draw" if value is None else ("win" if value > 0 else "loss")
                    counts[(state[4], label)] += 1
            print("table", table)
            print("class states", counts)
            print("bytes", len(data), "->", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
