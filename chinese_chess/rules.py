from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from .layout import BLACK, PIECES_PER_SIDE, RED
from .position import Move, Position


SEARCH_REPETITION_LIMIT = 2
GAME_REPETITION_LIMIT = 3
NATURAL_LIMIT_PLIES = 120
RULESET_SIMPLIFIED = "simplified_anti_repetition_v1"

REPETITION_DRAW = "repetition_draw"
MUTUAL_CHECK_DRAW = "mutual_check_draw"
LONG_CHECK_LOSS = "long_check_loss"
NATURAL_LIMIT_DRAW = "natural_limit_draw"
NO_LEGAL_MOVES = "no_legal_moves"
_CONTEXT_MASK = (1 << 64) - 1


def _mix_context(current: int, key: PositionKey) -> int:
    value = (
        current
        ^ key.zobrist_hash
        ^ ((key.side + 1) * 0x9E3779B97F4A7C15)
    ) & _CONTEXT_MASK
    value ^= value >> 30
    value = (value * 0xBF58476D1CE4E5B9) & _CONTEXT_MASK
    value ^= value >> 27
    value = (value * 0x94D049BB133111EB) & _CONTEXT_MASK
    return value ^ (value >> 31)


class PositionKey(NamedTuple):
    zobrist_hash: int
    side: int
    pieces: Tuple[int, ...]

    def __hash__(self) -> int:
        return self.zobrist_hash

    @classmethod
    def from_position(cls, position: Position) -> "PositionKey":
        return cls(
            position.zobrist_hash,
            position.side,
            tuple(position.pieces),
        )


class HistoryEntry(NamedTuple):
    move: Optional[Move]
    mover: Optional[int]
    key: PositionKey
    captured_piece: Optional[int]
    gave_check: Optional[bool]
    halfmove_clock: int
    fullmove_number: int


class RuleDecision(NamedTuple):
    reason: str
    loser: Optional[int]

    @property
    def is_draw(self) -> bool:
        return self.loser is None


def _check_cycle_loser(
    entries: Sequence[HistoryEntry],
) -> Tuple[Optional[int], bool]:
    checking = {}
    for side in (RED, BLACK):
        moves = [entry for entry in entries if entry.mover == side]
        checking[side] = bool(moves) and all(
            entry.gave_check for entry in moves
        )
    if checking[RED] and checking[BLACK]:
        return None, True
    if checking[RED]:
        return RED, False
    if checking[BLACK]:
        return BLACK, False
    return None, False


class RuleHistory:
    def __init__(self, root_position: Position) -> None:
        self.root_fen = root_position.fen()
        self.root_key = PositionKey.from_position(root_position)
        self._entries: List[HistoryEntry] = []
        self._active_counts: Dict[PositionKey, int] = {self.root_key: 1}
        self._active_start = 0
        self._context_hash = _mix_context(0, self.root_key)
        self._context_before: List[int] = []
        self._capture_age = 0
        self._capture_age_before: List[int] = []
        self._null_restore: List[
            Optional[Tuple[int, Dict[PositionKey, int]]]
        ] = []

    @classmethod
    def from_fen(
        cls,
        fen: str,
        moves: Sequence[str] = (),
    ) -> "RuleHistory":
        position = Position.from_fen(fen)
        history = cls(position)
        for coordinate in moves:
            move = next(
                (
                    candidate
                    for candidate in position.legal_moves()
                    if candidate.coordinate() == coordinate
                ),
                None,
            )
            if move is None:
                raise ValueError("illegal history move: {}".format(coordinate))
            captured_piece = position.piece_at(move.to_square)
            position.push(move)
            history.record_move(position, move, captured_piece)
        return history

    @property
    def entries(self) -> Tuple[HistoryEntry, ...]:
        return tuple(self._entries)

    @property
    def current_key(self) -> PositionKey:
        if self._entries:
            return self._entries[-1].key
        return self.root_key

    @property
    def plies_since_capture(self) -> int:
        return self._capture_age

    @property
    def context_hash(self) -> int:
        return self._context_hash

    def __len__(self) -> int:
        return len(self._entries)

    def record_move(
        self,
        position_after: Position,
        move: Move,
        captured_piece: Optional[int],
        compute_check: bool = True,
    ) -> None:
        mover = move.piece // PIECES_PER_SIDE
        if position_after.side == mover:
            raise ValueError("position must be recorded after the move")
        key = PositionKey.from_position(position_after)
        self._context_before.append(self._context_hash)
        self._context_hash = _mix_context(self._context_hash, key)
        self._capture_age_before.append(self._capture_age)
        if captured_piece is None:
            self._capture_age += 1
        else:
            self._capture_age = 0
        self._active_counts[key] = self._active_counts.get(key, 0) + 1
        self._null_restore.append(None)
        gave_check = None
        if compute_check:
            gave_check = position_after.is_in_check(position_after.side)
        self._entries.append(
            HistoryEntry(
                move,
                mover,
                key,
                captured_piece,
                gave_check,
                position_after.halfmove_clock,
                position_after.fullmove_number,
            )
        )

    def record_null(self, position_after: Position, mover: int) -> None:
        if position_after.side == mover:
            raise ValueError("null position must be recorded after the turn")
        self._context_before.append(self._context_hash)
        self._context_hash = 0
        self._capture_age_before.append(self._capture_age)
        self._null_restore.append((self._active_start, self._active_counts.copy()))
        self._active_start = len(self._entries) + 1
        self._active_counts = {}
        self._entries.append(
            HistoryEntry(
                None,
                mover,
                PositionKey.from_position(position_after),
                None,
                False,
                position_after.halfmove_clock,
                position_after.fullmove_number,
            )
        )

    def pop(self) -> HistoryEntry:
        entry = self._entries.pop()
        previous_context_hash = self._context_before.pop()
        previous_capture_age = self._capture_age_before.pop()
        restore = self._null_restore.pop()
        if entry.move is None:
            if restore is None:
                raise RuntimeError("missing null history state")
            self._active_start, self._active_counts = restore
        else:
            count = self._active_counts[entry.key] - 1
            if count:
                self._active_counts[entry.key] = count
            else:
                del self._active_counts[entry.key]
        self._context_hash = previous_context_hash
        self._capture_age = previous_capture_age
        return entry

    def truncate(self, ply_count: int) -> None:
        if ply_count < 0 or ply_count > len(self._entries):
            raise ValueError("history length out of range")
        while len(self._entries) > ply_count:
            self.pop()

    def occurrences(self, key: Optional[PositionKey] = None) -> Tuple[int, ...]:
        wanted = self.current_key if key is None else key
        plies = [0] if self._active_start == 0 and self.root_key == wanted else []
        plies.extend(
            index + 1
            for index, entry in enumerate(self._entries)
            if index >= self._active_start
            if entry.key == wanted
        )
        return tuple(plies)

    def occurrence_count(self, key: Optional[PositionKey] = None) -> int:
        wanted = self.current_key if key is None else key
        return self._active_counts.get(wanted, 0)

    def rebuild_position(self) -> Position:
        position = Position.from_fen(self.root_fen)
        for entry in self._entries:
            if entry.move is None:
                position.push_null()
            else:
                position.push(entry.move)
        return position

    def resolved_entries(self) -> Tuple[HistoryEntry, ...]:
        if all(
            entry.move is None or entry.gave_check is not None
            for entry in self._entries
        ):
            return self.entries
        position = Position.from_fen(self.root_fen)
        resolved: List[HistoryEntry] = []
        for entry in self._entries:
            if entry.move is None:
                position.push_null()
                resolved.append(entry)
            else:
                position.push(entry.move)
                resolved.append(
                    entry._replace(
                        gave_check=position.is_in_check(position.side)
                    )
                )
        return tuple(resolved)

    def copy(self) -> "RuleHistory":
        duplicate = RuleHistory.__new__(RuleHistory)
        duplicate.root_fen = self.root_fen
        duplicate.root_key = self.root_key
        duplicate._entries = list(self._entries)
        duplicate._active_counts = dict(self._active_counts)
        duplicate._active_start = self._active_start
        duplicate._context_hash = self._context_hash
        duplicate._context_before = list(self._context_before)
        duplicate._capture_age = self._capture_age
        duplicate._capture_age_before = list(self._capture_age_before)
        duplicate._null_restore = [
            None if restore is None else (restore[0], dict(restore[1]))
            for restore in self._null_restore
        ]
        return duplicate


def judge_simplified_rules(
    position: Position,
    history: RuleHistory,
    repetition_limit: int,
) -> Optional[RuleDecision]:
    if history.current_key != PositionKey.from_position(position):
        raise ValueError("position does not match rule history")
    repeated = history.occurrence_count() >= repetition_limit
    natural_limit = history.plies_since_capture >= NATURAL_LIMIT_PLIES
    if not repeated and not natural_limit:
        return None
    if not position.legal_moves():
        return RuleDecision(NO_LEGAL_MOVES, position.side)
    if repeated:
        occurrences = history.occurrences()
        previous_ply = occurrences[-2]
        cycle = history.resolved_entries()[previous_ply:]
        loser, mutual = _check_cycle_loser(cycle)
        if mutual:
            return RuleDecision(MUTUAL_CHECK_DRAW, None)
        if loser is not None:
            return RuleDecision(LONG_CHECK_LOSS, loser)
        return RuleDecision(REPETITION_DRAW, None)
    return RuleDecision(NATURAL_LIMIT_DRAW, None)
