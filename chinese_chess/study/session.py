from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from chinese_chess.core.position import Move, Position

from .game import StudyGame, StudyNode


@dataclass(frozen=True)
class StudyState:
    game: StudyGame
    current: StudyNode
    position: Position
    last_move: Optional[Move]
    can_previous: bool
    can_next: bool
    can_reset: bool


class StudySession:
    """Follows a verified study tree without rule adjudication or engine state."""

    def __init__(self, game: StudyGame) -> None:
        self.game = game
        self._current_id = game.root_id

    @property
    def current_id(self) -> str:
        return self._current_id

    def state(self) -> StudyState:
        current = self.game.nodes[self._current_id]
        return StudyState(
            game=self.game,
            current=current,
            position=Position.from_fen(current.fen),
            last_move=current.move,
            can_previous=current.parent_id is not None,
            can_next=bool(current.child_ids),
            can_reset=current.id != self.game.root_id,
        )

    def select(self, node_id: str) -> bool:
        if node_id not in self.game.nodes:
            return False
        self._current_id = node_id
        return True

    def previous(self) -> bool:
        current = self.game.nodes[self._current_id]
        if current.parent_id is None:
            return False
        self._current_id = current.parent_id
        return True

    def next(self) -> bool:
        current = self.game.nodes[self._current_id]
        if not current.child_ids:
            return False
        self._current_id = current.child_ids[0]
        return True

    def reset(self) -> bool:
        if self._current_id == self.game.root_id:
            return False
        self._current_id = self.game.root_id
        return True
