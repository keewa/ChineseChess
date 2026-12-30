from __future__ import annotations

import argparse
import struct
import zlib
from collections import Counter, deque
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from chinese_chess.endgame.tablebase import (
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
    ATTACKER_WIN,
    encode_state,
)

State = Tuple[int, int, Optional[int], Optional[int], int]


def _coords(square: int) -> Tuple[int, int]:
    return square % 9, square // 9


def _advisor_moves() -> dict:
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


def _kings_face(rk: int, bk: int, ba: Optional[int], bp: Optional[int]) -> bool:
    rc, rr = _coords(rk)
    bc, br = _coords(bk)
    if rc != bc:
        return False
    low, high = sorted((rr, br))
    for square in (ba, bp):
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
    ba: Optional[int],
    bp: Optional[int],
    side: int,
) -> bool:
    if rk == bk:
        return False
    for square in (ba, bp):
        if square is not None and (square == rk or square == bk):
            return False
    if ba is not None and bp is not None and ba == bp:
        return False
    if _kings_face(rk, bk, ba, bp):
        return False
    if side == 0 and _pawn_attacks(bp, bk):
        return False
    return True


def _moves(state: State) -> List[State]:
    rk, bk, ba, bp, side = state
    out: List[State] = []
    if side == 0:
        rc, rr = _coords(rk)
        for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nc, nr = rc + dc, rr + dr
            if 3 <= nc <= 5 and 0 <= nr <= 2:
                target = nr * 9 + nc
                if not _kings_face(target, bk, ba, bp):
                    out.append((target, bk, ba, bp, 1))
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
                if target == ba:
                    if _kings_face(rk, bk, None, target):
                        continue
                    out.append((rk, bk, None, target, 1))
                else:
                    if _kings_face(rk, bk, ba, target):
                        continue
                    out.append((rk, bk, ba, target, 1))
    else:
        bc, br = _coords(bk)
        for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nc, nr = bc + dc, br + dr
            if not (3 <= nc <= 5 and 7 <= nr <= 9):
                continue
            target = nr * 9 + nc
            if target == ba:
                continue
            if target == bp:
                if _kings_face(rk, target, ba, None):
                    continue
                out.append((rk, target, ba, None, 0))
            else:
                if _pawn_attacks(bp, target) or _kings_face(
                    rk, target, ba, bp
                ):
                    continue
                out.append((rk, target, ba, bp, 0))
        if ba is not None:
            for target in _ADVISOR_MOVES[ba]:
                if target == bk:
                    continue
                if target == bp:
                    if _kings_face(rk, bk, target, None):
                        continue
                    out.append((rk, bk, target, None, 0))
                else:
                    if _pawn_attacks(bp, bk) or _kings_face(
                        rk, bk, target, bp
                    ):
                        continue
                    out.append((rk, bk, target, bp, 0))
    return list(dict.fromkeys(out))


def build_states() -> List[State]:
    states: List[State] = []
    for rk in RED_KING_SQUARES:
        for bk in BLACK_KING_SQUARES:
            for ba in (None,) + ADVISOR_SQUARES:
                for bp in (None,) + PAWN_SQUARES:
                    for side in (0, 1):
                        if _state_legal(rk, bk, ba, bp, side):
                            states.append((rk, bk, ba, bp, side))
    return states


def solve() -> Tuple[List[State], List[Optional[int]]]:
    """Return legal states and their WDL value from the attacker's view.

    Values are 1 for an attacker win, 0 for a draw and -1 for a defender win.
    """
    states = build_states()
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


def build_table() -> bytes:
    states, values = solve()
    packed = bytearray(PAYLOAD_BYTES)
    for state, value in zip(states, values):
        if value != 1:
            continue
        index = encode_state(state[0], state[1], state[2], state[3], state[4])
        assert index is not None
        packed[index >> 2] |= 1 << ((index & 3) * 2)
    payload = bytes(packed)
    checksum = zlib.crc32(payload) & 0xFFFFFFFF
    return TABLE_HEADER.pack(TABLE_MAGIC, STATE_COUNT, checksum) + payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the single pawn vs single advisor WDL table"
    )
    parser.add_argument("--output", default=str(TABLE_PATH))
    parser.add_argument(
        "--summary",
        action="store_true",
        help="print state and outcome counts",
    )
    args = parser.parse_args(argv)
    states, values = solve()
    data = build_table()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    if args.summary:
        counts = Counter()
        for state, value in zip(states, values):
            if state[2] is not None and state[3] is not None:
                counts[(state[4], "draw" if value is None else ("win" if value > 0 else "loss"))] += 1
        print("states", len(states))
        print("class states", counts)
        print("bytes", len(data), "->", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
