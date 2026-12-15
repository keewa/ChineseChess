from __future__ import annotations

from typing import List, NamedTuple, Optional, Sequence, Tuple

from .layout import PIECES_PER_SIDE
from .position import Move, Position


class PositionKey(NamedTuple):
    zobrist_hash: int
    side: int
    pieces: Tuple[int, ...]

    @classmethod
    def from_position(cls, position: Position) -> "PositionKey":
        return cls(
            position.zobrist_hash,
            position.side,
            tuple(position.pieces),
        )


class HistoryEntry(NamedTuple):
    move: Move
    mover: int
    key: PositionKey
    captured_piece: Optional[int]
    gave_check: bool
    halfmove_clock: int
    fullmove_number: int


class RuleHistory:
    def __init__(self, root_position: Position) -> None:
        self.root_fen = root_position.fen()
        self.root_key = PositionKey.from_position(root_position)
        self._entries: List[HistoryEntry] = []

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

    def __len__(self) -> int:
        return len(self._entries)

    def record_move(
        self,
        position_after: Position,
        move: Move,
        captured_piece: Optional[int],
    ) -> None:
        mover = move.piece // PIECES_PER_SIDE
        if position_after.side == mover:
            raise ValueError("position must be recorded after the move")
        self._entries.append(
            HistoryEntry(
                move,
                mover,
                PositionKey.from_position(position_after),
                captured_piece,
                position_after.is_in_check(position_after.side),
                position_after.halfmove_clock,
                position_after.fullmove_number,
            )
        )

    def truncate(self, ply_count: int) -> None:
        if ply_count < 0 or ply_count > len(self._entries):
            raise ValueError("history length out of range")
        del self._entries[ply_count:]

    def occurrences(self, key: Optional[PositionKey] = None) -> Tuple[int, ...]:
        wanted = self.current_key if key is None else key
        plies = [0] if self.root_key == wanted else []
        plies.extend(
            index
            for index, entry in enumerate(self._entries, 1)
            if entry.key == wanted
        )
        return tuple(plies)

    def copy(self) -> "RuleHistory":
        duplicate = RuleHistory.__new__(RuleHistory)
        duplicate.root_fen = self.root_fen
        duplicate.root_key = self.root_key
        duplicate._entries = list(self._entries)
        return duplicate
