from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from chinese_chess.core.layout import PIECES_PER_SIDE
from chinese_chess.core.notation import translate_move
from chinese_chess.core.position import Move, Position
from chinese_chess.core.rules import RuleHistory

from .game import StudyGame, StudyNode


@dataclass(frozen=True)
class StudyMoveResult:
    move: Move
    before_position: Position
    captured_piece: Optional[int]
    followed_tree: bool


@dataclass(frozen=True)
class _FreeMove:
    move: Move
    notation: str
    by_engine: bool


@dataclass(frozen=True)
class StudyState:
    game: StudyGame
    current: StudyNode
    position: Position
    rule_history: RuleHistory
    last_move: Optional[Move]
    is_deviated: bool
    free_move_count: int
    free_last_notation: Optional[str]
    free_last_by_engine: bool
    can_previous: bool
    can_next: bool
    can_undo: bool
    can_redo: bool
    can_return_to_line: bool
    can_reset: bool


class StudySession:
    """Follows a study tree and keeps free trials separate from curated moves."""

    def __init__(self, game: StudyGame) -> None:
        self.game = game
        self._node_id = game.root_id
        self._free_moves: List[_FreeMove] = []
        self._redo_moves: List[_FreeMove] = []

    @property
    def current_id(self) -> str:
        return self._node_id

    @property
    def is_deviated(self) -> bool:
        return bool(self._free_moves)

    def _position(self) -> Position:
        position = Position.from_fen(self.game.nodes[self._node_id].fen)
        for record in self._free_moves:
            position.push(record.move)
        return position

    def _rule_history(self) -> RuleHistory:
        root = Position.from_fen(
            self.game.nodes[self.game.root_id].fen
        )
        history = RuleHistory(root)
        path: List[StudyNode] = []
        node = self.game.nodes[self._node_id]
        while node.parent_id is not None:
            path.append(node)
            node = self.game.nodes[node.parent_id]
        for record in reversed(path):
            move = record.move
            if move is None:
                raise RuntimeError("non-root study node has no move")
            captured = root.piece_at(move.to_square)
            root.push(move)
            history.record_move(root, move, captured)
        for record in self._free_moves:
            captured = root.piece_at(record.move.to_square)
            root.push(record.move)
            history.record_move(root, record.move, captured)
        return history

    def state(self) -> StudyState:
        current = self.game.nodes[self._node_id]
        deviated = self.is_deviated
        last_move = (
            self._free_moves[-1].move
            if self._free_moves
            else current.move
        )
        position = self._position()
        return StudyState(
            game=self.game,
            current=current,
            position=position,
            rule_history=self._rule_history(),
            last_move=last_move,
            is_deviated=deviated,
            free_move_count=len(self._free_moves),
            free_last_notation=(
                self._free_moves[-1].notation
                if self._free_moves
                else None
            ),
            free_last_by_engine=(
                self._free_moves[-1].by_engine
                if self._free_moves
                else False
            ),
            can_previous=(
                bool(self._free_moves)
                or (not deviated and current.parent_id is not None)
            ),
            can_next=(
                bool(self._redo_moves)
                or (not deviated and bool(current.child_ids))
            ),
            can_undo=deviated,
            can_redo=bool(self._redo_moves),
            can_return_to_line=bool(self._free_moves or self._redo_moves),
            can_reset=(
                deviated
                or bool(self._redo_moves)
                or current.id != self.game.root_id
            ),
        )

    def select(self, node_id: str) -> bool:
        if node_id not in self.game.nodes:
            return False
        self._node_id = node_id
        self._free_moves.clear()
        self._redo_moves.clear()
        return True

    def previous(self) -> bool:
        if self.is_deviated:
            return self.undo_free()
        current = self.game.nodes[self._node_id]
        if current.parent_id is None:
            return False
        self._node_id = current.parent_id
        self._redo_moves.clear()
        return True

    def next(self) -> bool:
        if self._redo_moves:
            return self.redo_free()
        if self.is_deviated:
            return False
        current = self.game.nodes[self._node_id]
        if not current.child_ids:
            return False
        self._node_id = current.child_ids[0]
        self._redo_moves.clear()
        return True

    def reset(self) -> bool:
        if (
            self._node_id == self.game.root_id
            and not self._free_moves
            and not self._redo_moves
        ):
            return False
        self._node_id = self.game.root_id
        self._free_moves.clear()
        self._redo_moves.clear()
        return True

    def undo_free(self) -> bool:
        if not self._free_moves:
            return False
        self._redo_moves.append(self._free_moves.pop())
        return True

    def redo_free(self) -> bool:
        if not self._redo_moves:
            return False
        self._free_moves.append(self._redo_moves.pop())
        return True

    def return_to_line(self) -> bool:
        if not self._free_moves and not self._redo_moves:
            return False
        self._free_moves.clear()
        self._redo_moves.clear()
        return True

    def legal_targets(self, from_square: int) -> Tuple[Move, ...]:
        position = self._position()
        piece = position.piece_at(from_square)
        if piece is None or piece // PIECES_PER_SIDE != position.side:
            return ()
        return tuple(
            move
            for move in position.legal_moves()
            if move.from_square == from_square
        )

    def play_move(
        self,
        from_square: int,
        to_square: int,
        *,
        by_engine: bool = False,
    ) -> Optional[StudyMoveResult]:
        position = self._position()
        piece = position.piece_at(from_square)
        if piece is None or piece // PIECES_PER_SIDE != position.side:
            return None
        move = next(
            (
                item
                for item in position.legal_moves()
                if item.from_square == from_square
                and item.to_square == to_square
            ),
            None,
        )
        if move is None:
            return None
        before = Position.from_fen(position.fen())
        captured = position.piece_at(to_square)
        notation = translate_move(position, move.coordinate()).text
        if not self._free_moves:
            current = self.game.nodes[self._node_id]
            matching_child = next(
                (
                    child_id
                    for child_id in current.child_ids
                    if self.game.nodes[child_id].move == move
                ),
                None,
            )
            if matching_child is not None:
                self._node_id = matching_child
                self._redo_moves.clear()
                return StudyMoveResult(
                    move=move,
                    before_position=before,
                    captured_piece=captured,
                    followed_tree=True,
                )
        self._free_moves.append(
            _FreeMove(move=move, notation=notation, by_engine=by_engine)
        )
        self._redo_moves.clear()
        return StudyMoveResult(
            move=move,
            before_position=before,
            captured_piece=captured,
            followed_tree=False,
        )
