from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from chinese_chess.core.layout import (
    ADVISOR,
    ADVISOR_TARGETS,
    BLACK,
    CANNON,
    ELEPHANT,
    ELEPHANT_TARGETS,
    HORSE,
    HORSE_TARGETS,
    KING,
    KING_TARGETS,
    PAWN,
    PAWN_TARGETS,
    PIECES_PER_SIDE,
    RAYS,
    RED,
    ROOK,
    SQUARE_COUNT,
    iter_bits,
)
from chinese_chess.core.position import Move, Position


GAME_REPETITION_LIMIT = 3
SEARCH_REPETITION_LIMIT = GAME_REPETITION_LIMIT
NATURAL_LIMIT_PLIES = 120
RULE_CRITICAL_PLIES = NATURAL_LIMIT_PLIES - 20
RULESET_SIMPLIFIED = "simplified_anti_repetition_v3"

REPETITION_DRAW = "repetition_draw"
MUTUAL_CHECK_DRAW = "mutual_check_draw"
MUTUAL_LONG_ATTACK_DRAW = "mutual_long_attack_draw"
LONG_CHECK_LOSS = "long_check_loss"
LONG_CHASE_LOSS = "long_chase_loss"
NATURAL_LIMIT_DRAW = "natural_limit_draw"
NO_LEGAL_MOVES = "no_legal_moves"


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


def _attacked_squares(position: Position, move: Move) -> List[int]:
    """Return captures geometrically available to the piece that just moved."""
    moving_color = move.piece // PIECES_PER_SIDE
    moving_type = move.piece % PIECES_PER_SIDE
    source = move.to_square
    targets: List[int] = []
    if moving_type == KING:
        mask = KING_TARGETS[moving_color][source]
        targets.extend(
            target
            for target in iter_bits(mask)
            if (
                (piece := position.piece_at(target)) is not None
                and piece // PIECES_PER_SIDE != moving_color
            )
        )
    elif moving_type == ADVISOR:
        mask = ADVISOR_TARGETS[moving_color][source]
        targets.extend(
            target
            for target in iter_bits(mask)
            if (
                (piece := position.piece_at(target)) is not None
                and piece // PIECES_PER_SIDE != moving_color
            )
        )
    elif moving_type == ELEPHANT:
        for target, blocker in ELEPHANT_TARGETS[moving_color][source]:
            piece = position.piece_at(target)
            if (
                position.piece_at(blocker) is None
                and piece is not None
                and piece // PIECES_PER_SIDE != moving_color
            ):
                targets.append(target)
    elif moving_type == HORSE:
        for target in HORSE_TARGETS[moving_color][source]:
            if (
                position.piece_at(target.blocker) is None
                and (piece := position.piece_at(target.target)) is not None
                and piece // PIECES_PER_SIDE != moving_color
            ):
                targets.append(target.target)
    elif moving_type == PAWN:
        mask = PAWN_TARGETS[moving_color][source]
        targets.extend(
            target
            for target in iter_bits(mask)
            if (
                (piece := position.piece_at(target)) is not None
                and piece // PIECES_PER_SIDE != moving_color
            )
        )
    elif moving_type in (ROOK, CANNON):
        for ray in RAYS[source]:
            screen_found = moving_type == ROOK
            for target in ray:
                piece = position.piece_at(target)
                if piece is None:
                    continue
                if screen_found:
                    if piece // PIECES_PER_SIDE != moving_color:
                        targets.append(target)
                    break
                screen_found = True
    return targets


def _cycle_actions(
    entries: Sequence[HistoryEntry],
    start_key: PositionKey,
) -> Tuple[Optional[int], ...]:
    position = Position(list(start_key.pieces), start_key.side)
    identities = [-1] * SQUARE_COUNT
    next_identity = 0
    for square_index in range(SQUARE_COUNT):
        if position.piece_at(square_index) is not None:
            identities[square_index] = next_identity
            next_identity += 1
    actions = {RED: [], BLACK: []}
    for entry in entries:
        move = entry.move
        if move is None:
            return ()
        moving_identity = identities[move.from_square]
        identities[move.from_square] = -1
        identities[move.to_square] = moving_identity
        position.push(move)
        if entry.gave_check:
            actions[entry.mover].append((True, ()))
            continue
        chased = tuple(
            identities[target]
            for target in _attacked_squares(position, move)
            if identities[target] >= 0
        )
        actions[entry.mover].append((False, chased))

    result = []
    for side in (RED, BLACK):
        moves = actions[side]
        all_check = bool(moves) and all(check for check, _ in moves)
        common_targets = None
        for check, targets in moves:
            if check or not targets:
                common_targets = ()
                break
            current = set(targets)
            common_targets = (
                current if common_targets is None else common_targets & current
            )
        all_chase = bool(common_targets)
        result.append(
            LONG_CHECK_LOSS if all_check
            else LONG_CHASE_LOSS if all_chase
            else None
        )
    return tuple(result)


def _closed_long_check_loser(
    entries: Sequence[HistoryEntry],
    root_key: PositionKey,
    previous_ply: int,
    current_ply: int,
) -> Optional[int]:
    start_key = root_key if previous_ply == 0 else entries[previous_ply - 1].key
    actions = _cycle_actions(entries[previous_ply:current_ply], start_key)
    if len(actions) != 2:
        return None
    if actions[RED] == LONG_CHECK_LOSS and actions[BLACK] is None:
        return RED
    if actions[BLACK] == LONG_CHECK_LOSS and actions[RED] is None:
        return BLACK
    return None


def latest_closed_long_check_loser(
    history: RuleHistory,
) -> Optional[int]:
    occurrences = history.occurrences()
    if len(occurrences) < 2:
        return None
    entries = history.resolved_entries()
    return _closed_long_check_loser(
        entries,
        history.root_key,
        occurrences[-2],
        occurrences[-1],
    )


def has_closed_long_check_cycle(history: RuleHistory) -> bool:
    entries = history.resolved_entries()
    occurrences_by_key: Dict[PositionKey, List[int]] = {
        history.root_key: [0],
    }
    for index, entry in enumerate(entries, 1):
        occurrences_by_key.setdefault(entry.key, []).append(index)
    for plies in occurrences_by_key.values():
        for previous_ply, current_ply in zip(plies, plies[1:]):
            if _closed_long_check_loser(
                entries,
                history.root_key,
                previous_ply,
                current_ply,
            ) is not None:
                return True
    return False


class RuleHistory:
    def __init__(self, root_position: Position) -> None:
        self.root_fen = root_position.fen()
        self.root_key = PositionKey.from_position(root_position)
        self._entries: List[HistoryEntry] = []
        self._active_counts: Dict[PositionKey, int] = {self.root_key: 1}
        self._active_start = 0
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

    def entries_to_coordinates(self) -> Tuple[str, ...]:
        return tuple(
            entry.move.coordinate()
            for entry in self._entries
            if entry.move is not None
        )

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
    natural_limit_enabled: bool = True,
) -> Optional[RuleDecision]:
    if history.current_key != PositionKey.from_position(position):
        raise ValueError("position does not match rule history")
    repeated = history.occurrence_count() >= repetition_limit
    natural_limit = (
        natural_limit_enabled
        and history.plies_since_capture >= NATURAL_LIMIT_PLIES
    )
    if not repeated and not natural_limit:
        return None
    if not position.legal_moves():
        return RuleDecision(NO_LEGAL_MOVES, position.side)
    if repeated:
        occurrences = history.occurrences()
        previous_ply = occurrences[-2]
        resolved = history.resolved_entries()
        cycle = resolved[previous_ply:]
        start_key = (
            history.root_key
            if previous_ply == 0
            else resolved[previous_ply - 1].key
        )
        actions = _cycle_actions(cycle, start_key)
        if len(actions) != 2:
            return RuleDecision(REPETITION_DRAW, None)
        if actions[RED] is not None and actions[BLACK] is not None:
            reason = (
                MUTUAL_CHECK_DRAW
                if actions[RED] == LONG_CHECK_LOSS
                and actions[BLACK] == LONG_CHECK_LOSS
                else MUTUAL_LONG_ATTACK_DRAW
            )
            return RuleDecision(reason, None)
        for side in (RED, BLACK):
            if actions[side] is not None:
                return RuleDecision(actions[side], side)
        return RuleDecision(REPETITION_DRAW, None)
    return RuleDecision(NATURAL_LIMIT_DRAW, None)
