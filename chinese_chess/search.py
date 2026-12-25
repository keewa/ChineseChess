from __future__ import annotations

import argparse
import inspect
import os
import sys
import time
from functools import lru_cache
from typing import Callable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from .evaluation import (
    BASELINE_EVALUATOR,
    PIECE_VALUES,
    EvaluationContext,
    Evaluator,
    evaluate_for_side,
)
from .layout import CANNON, HORSE, PIECES_PER_SIDE, ROOK, SQUARE_COUNT
from .nnue import NNUEEvaluator
from .nnue.model import PARAMETER_NAMES
from .position import Move, Position, START_FEN
from .rules import (
    RULE_CRITICAL_PLIES,
    SEARCH_REPETITION_LIMIT,
    PositionKey,
    RuleHistory,
    judge_simplified_rules,
)

MATE_SCORE = 1_000_000
INFINITY = 2_000_000
STOP_CHECK_INTERVAL = 256
MAX_HISTORY_SCORE = 10_000
ROOT_MOVE_BONUS = 2_000_000
CAPTURE_BONUS = 1_000_000
KILLER_BONUS = (900_000, 800_000)
TT_MOVE_BONUS = 1_500_000
MAX_QUIESCENCE_PLY = 8
NULL_MOVE_MIN_DEPTH = 4
NULL_MOVE_REDUCTION = 2
MAX_EXTENSIONS_PER_LINE = 1
LATE_MOVE_REDUCTION_MIN_DEPTH = 4
LATE_MOVE_REDUCTION_MIN_INDEX = 4
LATE_MOVE_REDUCTION_PLIES = 1
TRANSPOSITION_TABLE_SIZE = 1 << 18
SHALLOW_TRANSPOSITION_SIZE_LOG = 18
DEEP_TRANSPOSITION_SIZE_LOG = 20
DEEP_TRANSPOSITION_DEPTH_THRESHOLD = 10
MATE_DISTANCE_THRESHOLD = MATE_SCORE - 1_000
TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2
MATE_POLICY_FIRST = "first"
MATE_POLICY_SHORTEST = "shortest"
MATE_POLICIES = (MATE_POLICY_FIRST, MATE_POLICY_SHORTEST)
DEFAULT_ROOT_SCORE_LIMIT = 3


def mate_distance(score: int) -> Optional[int]:
    if abs(score) < MATE_DISTANCE_THRESHOLD:
        return None
    return MATE_SCORE - abs(score)


class IterationInfo(NamedTuple):
    depth: int
    score: int
    nodes: int
    principal_variation: Tuple[Move, ...]

    @property
    def mate_plies(self) -> Optional[int]:
        return mate_distance(self.score)


class RootScore(NamedTuple):
    move: Move
    score: int


class SearchResult(NamedTuple):
    best_move: Optional[Move]
    score: int
    depth: int
    nodes: int
    principal_variation: Tuple[Move, ...]
    iterations: Tuple[IterationInfo, ...]
    root_scores: Tuple[RootScore, ...] = ()
    root_score_nodes: int = 0

    @property
    def mate_plies(self) -> Optional[int]:
        return mate_distance(self.score)


class _SearchStopped(Exception):
    pass


class _StopNativeSearch(Exception):
    pass


class _TranspositionEntry(NamedTuple):
    key: int
    depth: int
    score: int
    bound: int
    best_move: Optional[Move]
    extensions_left: int = MAX_EXTENSIONS_PER_LINE
    recapture_square: Optional[int] = None


class _Search:
    def __init__(
        self,
        deadline: Optional[float] = None,
        stop_requested: Optional[Callable[[], bool]] = None,
        rule_history: Optional[RuleHistory] = None,
        node_limit: Optional[int] = None,
        evaluator: Evaluator = BASELINE_EVALUATOR,
        position: Optional[Position] = None,
    ) -> None:
        self.nodes = 0
        self.deadline = deadline
        self.stop_requested = stop_requested
        self.rule_history = rule_history
        self.node_limit = node_limit
        self.evaluator = evaluator
        self.updates_evaluation = evaluator.stateful
        self.evaluation: Optional[EvaluationContext] = (
            evaluator.new_context(position) if position is not None else None
        )
        self.history = [
            [0] * SQUARE_COUNT for _ in range(PIECES_PER_SIDE * 2)
        ]
        self.killers: List[List[Optional[Move]]] = []
        self.transposition_table: List[Optional[_TranspositionEntry]] = [
            None
        ] * TRANSPOSITION_TABLE_SIZE

    def _prepare_evaluation(self, position: Position) -> None:
        if self.evaluation is None:
            self.evaluation = self.evaluator.new_context(position)

    def _score(self, position: Position) -> int:
        if self.evaluator is BASELINE_EVALUATOR:
            return evaluate_for_side(position)
        assert self.evaluation is not None
        return self.evaluation.score_for_side(position)

    def _table_key(self, position: Position) -> int:
        return position.zobrist_hash

    def _rule_critical(self) -> bool:
        return (
            self.rule_history is not None
            and self.rule_history.plies_since_capture >= RULE_CRITICAL_PLIES
        )

    def should_stop(self) -> bool:
        if self.node_limit is not None and self.nodes >= self.node_limit:
            return True
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            return True
        return bool(self.stop_requested and self.stop_requested())

    def check_stop(self) -> None:
        if (
            self.node_limit is not None
            or self.nodes % STOP_CHECK_INTERVAL == 0
        ) and self.should_stop():
            raise _SearchStopped

    def _killer_moves(self, ply: int) -> List[Optional[Move]]:
        while len(self.killers) <= ply:
            self.killers.append([None, None])
        return self.killers[ply]

    def _move_score(
        self,
        position: Position,
        move: Move,
        ply: int,
        root_best: Optional[Move],
        tt_move: Optional[Move],
    ) -> int:
        if move == root_best:
            return ROOT_MOVE_BONUS
        if move == tt_move:
            return TT_MOVE_BONUS

        captured = position.piece_at(move.to_square)
        if captured is not None:
            victim_value = PIECE_VALUES[captured % PIECES_PER_SIDE]
            attacker_value = PIECE_VALUES[move.piece % PIECES_PER_SIDE]
            return CAPTURE_BONUS + victim_value * 10 - attacker_value

        killers = self._killer_moves(ply)
        if move == killers[0]:
            return KILLER_BONUS[0]
        if move == killers[1]:
            return KILLER_BONUS[1]
        return self.history[move.piece][move.to_square]

    def order_moves(
        self,
        position: Position,
        moves: List[Move],
        ply: int,
        root_best: Optional[Move] = None,
        tt_move: Optional[Move] = None,
    ) -> List[Move]:
        return sorted(
            moves,
            key=lambda move: self._move_score(
                position,
                move,
                ply,
                root_best,
                tt_move,
            ),
            reverse=True,
        )

    def probe(self, position: Position) -> Optional[_TranspositionEntry]:
        if self._rule_critical():
            return None
        key = self._table_key(position)
        index = key % TRANSPOSITION_TABLE_SIZE
        entry = self.transposition_table[index]
        if entry is None or entry.key != key:
            return None
        return entry

    def store(
        self,
        position: Position,
        depth: int,
        score: int,
        bound: int,
        best_move: Optional[Move],
        ply: int,
        extensions_left: int = MAX_EXTENSIONS_PER_LINE,
        recapture_square: Optional[int] = None,
    ) -> None:
        if self._rule_critical():
            return
        key = self._table_key(position)
        index = key % TRANSPOSITION_TABLE_SIZE
        old_entry = self.transposition_table[index]
        if (
            old_entry is not None
            and old_entry.key != key
            and (old_entry.depth, old_entry.extensions_left)
            > (depth, extensions_left)
        ):
            return
        if (
            old_entry is not None
            and old_entry.key == key
            and (old_entry.depth, old_entry.extensions_left)
            > (depth, extensions_left)
        ):
            return
        if (
            old_entry is not None
            and old_entry.key == key
            and old_entry.depth == depth
            and old_entry.extensions_left == extensions_left
            and old_entry.bound == TT_EXACT
            and bound != TT_EXACT
        ):
            return
        self.transposition_table[index] = _TranspositionEntry(
            key,
            depth,
            self._score_to_table(score, ply),
            bound,
            best_move,
            extensions_left,
            recapture_square,
        )

    def _score_to_table(self, score: int, ply: int) -> int:
        if score >= MATE_DISTANCE_THRESHOLD:
            return score + ply
        if score <= -MATE_DISTANCE_THRESHOLD:
            return score - ply
        return score

    def _score_from_table(self, score: int, ply: int) -> int:
        if score >= MATE_DISTANCE_THRESHOLD:
            return score - ply
        if score <= -MATE_DISTANCE_THRESHOLD:
            return score + ply
        return score

    def can_null_move(
        self,
        position: Position,
        depth: int,
        beta: int,
        previous_was_null: bool = False,
    ) -> bool:
        if depth < NULL_MOVE_MIN_DEPTH:
            return False
        if previous_was_null:
            return False
        if self._rule_critical():
            return False
        if abs(beta) >= MATE_DISTANCE_THRESHOLD:
            return False
        if position.is_in_check(position.side):
            return False

        base = position.side * PIECES_PER_SIDE
        attacking_material = (
            position.pieces[base + HORSE]
            | position.pieces[base + ROOK]
            | position.pieces[base + CANNON]
        )
        return bool(attacking_material)

    def _rule_result(
        self,
        position: Position,
        ply: int,
    ) -> Optional[Tuple[int, Tuple[Move, ...]]]:
        if ply == 0 or self.rule_history is None:
            return None
        decision = judge_simplified_rules(
            position,
            self.rule_history,
            SEARCH_REPETITION_LIMIT,
        )
        if decision is None:
            return None
        if decision.loser is None:
            return 0, ()
        if decision.loser == position.side:
            return -MATE_SCORE + ply, ()
        return MATE_SCORE - ply, ()

    def has_legal_move(self, position: Position, moves: Sequence[Move]) -> bool:
        moving_color = position.side
        enemy_king_bit = 1 << position.king_square(moving_color ^ 1)
        for move in moves:
            if enemy_king_bit & (1 << move.to_square):
                continue
            undo = position.push(move)
            try:
                if not position.is_in_check(moving_color):
                    return True
            finally:
                position.pop(undo)
        return False

    def record_cutoff(
        self,
        position: Position,
        move: Move,
        depth: int,
        ply: int,
    ) -> None:
        if position.piece_at(move.to_square) is not None:
            return

        killers = self._killer_moves(ply)
        if move != killers[0]:
            killers[1] = killers[0]
            killers[0] = move

        history = self.history[move.piece]
        history[move.to_square] = min(
            history[move.to_square] + depth * depth,
            MAX_HISTORY_SCORE,
        )

    def quiescence(
        self,
        position: Position,
        alpha: int,
        beta: int,
        ply: int,
        quiescence_ply: int = 0,
        check_cycle_path: Tuple[int, ...] = (),
    ) -> Tuple[int, Tuple[Move, ...]]:
        self.nodes += 1
        self.check_stop()
        self._prepare_evaluation(position)

        in_check = position.is_in_check(position.side)
        if quiescence_ply >= MAX_QUIESCENCE_PLY and not in_check:
            return self._score(position), ()
        next_check_cycle_path = check_cycle_path
        if quiescence_ply >= MAX_QUIESCENCE_PLY:
            key = self._table_key(position)
            if key in check_cycle_path:
                return 0, ()
            next_check_cycle_path = check_cycle_path + (key,)

        best_score = -INFINITY
        best_variation: Tuple[Move, ...] = ()
        if not in_check:
            best_score = self._score(position)
            if best_score >= beta:
                return best_score, ()
            if best_score > alpha:
                alpha = best_score
            moves = position.pseudo_legal_capture_moves()
        else:
            moves = position.pseudo_legal_moves()

        moves = self.order_moves(position, moves, ply)
        legal_move_found = False
        moving_color = position.side
        enemy_king_bit = 1 << position.king_square(moving_color ^ 1)
        for move in moves:
            if enemy_king_bit & (1 << move.to_square):
                continue
            undo = position.push(move)
            if self.updates_evaluation:
                assert self.evaluation is not None
                try:
                    self.evaluation.push(move, undo[1])
                except BaseException:
                    position.pop(undo)
                    raise
            try:
                if position.is_in_check(moving_color):
                    continue
                legal_move_found = True
                child_score, child_variation = self.quiescence(
                    position,
                    -beta,
                    -alpha,
                    ply + 1,
                    quiescence_ply + 1,
                    next_check_cycle_path,
                )
            finally:
                if self.updates_evaluation:
                    assert self.evaluation is not None
                    try:
                        self.evaluation.pop()
                    finally:
                        position.pop(undo)
                else:
                    position.pop(undo)

            score = -child_score
            if score > best_score:
                best_score = score
                best_variation = (move,) + child_variation
            if score > alpha:
                alpha = score
            if alpha >= beta:
                self.record_cutoff(position, move, 1, ply)
                break

        if in_check and not legal_move_found:
            return -MATE_SCORE + ply, ()

        return best_score, best_variation

    def negamax(
        self,
        position: Position,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        root_best: Optional[Move] = None,
        extensions_left: int = MAX_EXTENSIONS_PER_LINE,
        in_check: Optional[bool] = None,
        recapture_square: Optional[int] = None,
        previous_was_null: bool = False,
    ) -> Tuple[int, Tuple[Move, ...]]:
        self.nodes += 1
        self.check_stop()
        self._prepare_evaluation(position)
        rule_result = self._rule_result(position, ply)
        if rule_result is not None:
            return rule_result
        if depth == 0:
            return self.quiescence(position, alpha, beta, ply)

        original_alpha = alpha
        zero_window = beta - alpha == 1
        entry = self.probe(position)
        tt_move = entry.best_move if entry is not None else None
        if (
            entry is not None
            and entry.depth >= depth
            and entry.extensions_left == extensions_left
            and entry.recapture_square == recapture_square
            and zero_window
        ):
            score = self._score_from_table(entry.score, ply)
            if entry.bound == TT_EXACT:
                return score, ()
            if entry.bound == TT_LOWER and score >= beta:
                return score, ()
            if entry.bound == TT_UPPER and score <= alpha:
                return score, ()

        moves = position.pseudo_legal_moves()
        if not moves:
            return -MATE_SCORE + ply, ()

        if self.can_null_move(
            position,
            depth,
            beta,
            previous_was_null,
        ):
            if not self.has_legal_move(position, moves):
                return -MATE_SCORE + ply, ()
            null_mover = position.side
            undo_null = position.push_null()
            if self.rule_history is not None:
                self.rule_history.record_null(position, null_mover)
            try:
                child_score, _ = self.negamax(
                    position,
                    depth - 1 - NULL_MOVE_REDUCTION,
                    -beta,
                    -beta + 1,
                    ply + 1,
                    extensions_left=extensions_left,
                    in_check=False,
                    recapture_square=None,
                    previous_was_null=True,
                )
            finally:
                if self.rule_history is not None:
                    self.rule_history.pop()
                position.pop_null(undo_null)
            score = -child_score
            if score >= beta:
                self.store(
                    position,
                    depth,
                    score,
                    TT_LOWER,
                    None,
                    ply,
                    extensions_left,
                    recapture_square=None,
                )
                return score, ()

        if in_check is None:
            node_in_check = position.is_in_check(position.side)
        else:
            node_in_check = in_check
        moves = self.order_moves(
            position,
            moves,
            ply,
            root_best,
            tt_move,
        )

        best_score = -INFINITY
        best_variation: Tuple[Move, ...] = ()
        legal_move_found = False
        searched_moves = 0
        moving_color = position.side
        enemy_king_bit = 1 << position.king_square(moving_color ^ 1)
        killers = self._killer_moves(ply)
        rule_critical = self._rule_critical()
        for move in moves:
            if enemy_king_bit & (1 << move.to_square):
                continue
            undo = position.push(move)
            if self.updates_evaluation:
                assert self.evaluation is not None
                try:
                    self.evaluation.push(move, undo[1])
                except BaseException:
                    position.pop(undo)
                    raise
            if self.rule_history is not None:
                self.rule_history.record_move(
                    position,
                    move,
                    undo[1],
                    compute_check=False,
                )
            try:
                if position.is_in_check(moving_color):
                    continue
                first_legal_move = searched_moves == 0
                move_index = searched_moves
                legal_move_found = True
                searched_moves += 1
                gives_check = position.is_in_check(position.side)
                immediate_recapture = (
                    recapture_square is not None
                    and undo[1] is not None
                    and move.to_square == recapture_square
                )
                if (
                    (gives_check or immediate_recapture)
                    and extensions_left > 0
                ):
                    child_depth = depth
                    child_extensions = extensions_left - 1
                else:
                    child_depth = depth - 1
                    child_extensions = extensions_left
                child_recapture = (
                    move.to_square
                    if undo[1] is not None
                    else None
                )

                can_reduce = (
                    not first_legal_move
                    and ply > 0
                    and zero_window
                    and depth >= LATE_MOVE_REDUCTION_MIN_DEPTH
                    and move_index >= LATE_MOVE_REDUCTION_MIN_INDEX
                    and not node_in_check
                    and not gives_check
                    and undo[1] is None
                    and not rule_critical
                    and move != tt_move
                    and move != killers[0]
                    and move != killers[1]
                )
                if can_reduce:
                    child_score, child_variation = self.negamax(
                        position,
                        child_depth - LATE_MOVE_REDUCTION_PLIES,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        extensions_left=child_extensions,
                        in_check=gives_check,
                        recapture_square=child_recapture,
                        previous_was_null=False,
                    )
                    score = -child_score
                    if score > alpha:
                        child_score, child_variation = self.negamax(
                            position,
                            child_depth,
                            -beta,
                            -alpha,
                            ply + 1,
                            extensions_left=child_extensions,
                            in_check=gives_check,
                            recapture_square=child_recapture,
                            previous_was_null=False,
                        )
                        score = -child_score
                elif first_legal_move:
                    child_score, child_variation = self.negamax(
                        position,
                        child_depth,
                        -beta,
                        -alpha,
                        ply + 1,
                        extensions_left=child_extensions,
                        in_check=gives_check,
                        recapture_square=child_recapture,
                        previous_was_null=False,
                    )
                    score = -child_score
                else:
                    child_score, child_variation = self.negamax(
                        position,
                        child_depth,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        extensions_left=child_extensions,
                        in_check=gives_check,
                        recapture_square=child_recapture,
                        previous_was_null=False,
                    )
                    score = -child_score
                    if alpha < score < beta:
                        child_score, child_variation = self.negamax(
                            position,
                            child_depth,
                            -beta,
                            -alpha,
                            ply + 1,
                            extensions_left=child_extensions,
                            in_check=gives_check,
                            recapture_square=child_recapture,
                            previous_was_null=False,
                        )
                        score = -child_score
            finally:
                if self.rule_history is not None:
                    self.rule_history.pop()
                if self.updates_evaluation:
                    assert self.evaluation is not None
                    try:
                        self.evaluation.pop()
                    finally:
                        position.pop(undo)
                else:
                    position.pop(undo)

            if score > best_score:
                best_score = score
                best_variation = (move,) + child_variation
            if score > alpha:
                alpha = score
            if alpha >= beta:
                self.record_cutoff(
                    position,
                    move,
                    depth,
                    ply,
                )
                break

        if not legal_move_found:
            return -MATE_SCORE + ply, ()

        if best_score >= beta:
            bound = TT_LOWER
        elif best_score <= original_alpha:
            bound = TT_UPPER
        else:
            bound = TT_EXACT
        best_move = best_variation[0] if best_variation else None
        self.store(
            position,
            depth,
            best_score,
            bound,
            best_move,
            ply,
            extensions_left,
            recapture_square,
        )
        return best_score, best_variation

    def search_root_excluding(
        self,
        position: Position,
        depth: int,
        excluded: set[Move],
        root_best: Optional[Move] = None,
    ) -> Tuple[int, Tuple[Move, ...]]:
        self.nodes += 1
        self.check_stop()
        moves = position.pseudo_legal_moves()
        if not moves:
            return -MATE_SCORE, ()
        moves = self.order_moves(position, moves, 0, root_best, None)
        alpha = -INFINITY
        beta = INFINITY
        best_score = -INFINITY
        best_variation: Tuple[Move, ...] = ()
        legal_move_found = False
        moving_color = position.side
        enemy_king_bit = 1 << position.king_square(moving_color ^ 1)
        for move in moves:
            if move in excluded or enemy_king_bit & (1 << move.to_square):
                continue
            undo = position.push(move)
            if self.updates_evaluation:
                assert self.evaluation is not None
                self.evaluation.push(move, undo[1])
            if self.rule_history is not None:
                self.rule_history.record_move(
                    position,
                    move,
                    undo[1],
                    compute_check=False,
                )
            try:
                if position.is_in_check(moving_color):
                    continue
                first_legal_move = not legal_move_found
                legal_move_found = True
                gives_check = position.is_in_check(position.side)
                if gives_check:
                    child_depth = depth
                    child_extensions = MAX_EXTENSIONS_PER_LINE - 1
                else:
                    child_depth = depth - 1
                    child_extensions = MAX_EXTENSIONS_PER_LINE
                child_recapture = (
                    move.to_square if undo[1] is not None else None
                )
                if first_legal_move:
                    child_score, child_variation = self.negamax(
                        position,
                        child_depth,
                        -beta,
                        -alpha,
                        1,
                        extensions_left=child_extensions,
                        in_check=gives_check,
                        recapture_square=child_recapture,
                        previous_was_null=False,
                    )
                    score = -child_score
                else:
                    child_score, child_variation = self.negamax(
                        position,
                        child_depth,
                        -alpha - 1,
                        -alpha,
                        1,
                        extensions_left=child_extensions,
                        in_check=gives_check,
                        recapture_square=child_recapture,
                        previous_was_null=False,
                    )
                    score = -child_score
                    if alpha < score < beta:
                        child_score, child_variation = self.negamax(
                            position,
                            child_depth,
                            -beta,
                            -alpha,
                            1,
                            extensions_left=child_extensions,
                            in_check=gives_check,
                            recapture_square=child_recapture,
                            previous_was_null=False,
                        )
                        score = -child_score
            finally:
                if self.rule_history is not None:
                    self.rule_history.pop()
                if self.updates_evaluation:
                    assert self.evaluation is not None
                    try:
                        self.evaluation.pop()
                    finally:
                        position.pop(undo)
                else:
                    position.pop(undo)
            if score > best_score:
                best_score = score
                best_variation = (move,) + child_variation
            if score > alpha:
                alpha = score
        if not legal_move_found:
            return -MATE_SCORE, ()
        return best_score, best_variation


def _validate_root_score_options(
    root_score_margin: Optional[int],
    root_score_limit: Optional[int],
) -> Tuple[Optional[int], Optional[int]]:
    if root_score_margin is None:
        return None, None
    margin = int(root_score_margin)
    if margin < 0:
        raise ValueError("root score margin cannot be negative")
    if root_score_limit is None:
        return margin, None
    limit = int(root_score_limit)
    if limit < 1:
        raise ValueError("root score limit must be at least 1")
    return margin, limit


def _search_root_scores_python(
    searcher: _Search,
    position: Position,
    completed_depth: int,
    best_move: Optional[Move],
    best_score: int,
    margin: int,
    limit: Optional[int],
) -> Tuple[Tuple[RootScore, ...], int]:
    if completed_depth < 1 or best_move is None:
        return (), 0
    root_moves = position.legal_moves()
    if not root_moves:
        return (), 0
    max_candidates = (
        len(root_moves)
        if limit is None
        else min(limit, len(root_moves))
    )
    candidates = [RootScore(best_move, int(best_score))]
    excluded = {best_move}
    original_node_limit = searcher.node_limit
    original_nodes = searcher.nodes
    searcher.node_limit = None
    searcher.nodes = 0
    try:
        for _ in range(max_candidates - 1):
            try:
                score, variation = searcher.search_root_excluding(
                    position,
                    completed_depth,
                    excluded,
                )
            except _SearchStopped:
                break
            if not variation:
                break
            move = variation[0]
            if best_score - score > margin:
                break
            candidates.append(RootScore(move, int(score)))
            excluded.add(move)
    finally:
        root_score_nodes = int(searcher.nodes)
        searcher.node_limit = original_node_limit
        searcher.nodes = original_nodes
    candidates.sort(
        key=lambda item: (
            -item.score,
            0 if item.move == best_move else 1,
        )
    )
    return tuple(candidates[:max_candidates]), root_score_nodes


def _search_python(
    position: Position,
    max_depth: int = 3,
    deadline: Optional[float] = None,
    stop_requested: Optional[Callable[[], bool]] = None,
    on_iteration: Optional[Callable[[IterationInfo], None]] = None,
    rule_history: Optional[RuleHistory] = None,
    node_limit: Optional[int] = None,
    evaluator: Evaluator = BASELINE_EVALUATOR,
    mate_policy: str = MATE_POLICY_SHORTEST,
    root_score_margin: Optional[int] = None,
    root_score_limit: Optional[int] = DEFAULT_ROOT_SCORE_LIMIT,
) -> SearchResult:
    if max_depth < 1:
        raise ValueError("max depth must be at least 1")
    if node_limit is not None and node_limit < 1:
        raise ValueError("node limit must be at least 1")
    if mate_policy not in MATE_POLICIES:
        raise ValueError("unknown mate policy: {}".format(mate_policy))
    margin, limit = _validate_root_score_options(
        root_score_margin,
        root_score_limit,
    )

    root_moves = position.legal_moves()
    if not root_moves:
        return SearchResult(None, -MATE_SCORE, 0, 0, (), ())

    if rule_history is None:
        search_history = RuleHistory(position)
    else:
        search_history = rule_history.copy()
        if search_history.current_key != PositionKey.from_position(position):
            raise ValueError("search position does not match rule history")
    searcher = _Search(
        deadline,
        stop_requested,
        search_history,
        node_limit,
        evaluator,
        position,
    )
    iterations: List[IterationInfo] = []
    previous_best: Optional[Move] = None
    fallback = root_moves[0]
    last_score = searcher._score(position)
    last_variation: Tuple[Move, ...] = (fallback,)
    shortest_win: Optional[int] = None

    for depth in range(1, max_depth + 1):
        if searcher.should_stop():
            break
        if (
            mate_policy == MATE_POLICY_SHORTEST
            and shortest_win is not None
            and depth >= shortest_win
        ):
            break
        nodes_before = searcher.nodes
        try:
            score, variation = searcher.negamax(
                position,
                depth,
                -INFINITY,
                INFINITY,
                0,
                previous_best,
            )
        except _SearchStopped:
            break
        last_score = score
        last_variation = variation
        if last_variation:
            previous_best = last_variation[0]
        info = IterationInfo(
            depth,
            last_score,
            searcher.nodes - nodes_before,
            last_variation,
        )
        iterations.append(info)
        if on_iteration is not None:
            on_iteration(info)
        mate_plies = info.mate_plies
        if mate_policy == MATE_POLICY_FIRST and mate_plies is not None:
            break
        if mate_policy == MATE_POLICY_SHORTEST:
            shortest_win = (
                mate_plies
                if mate_plies is not None and last_score > 0
                else None
            )

    normal_nodes = int(searcher.nodes)
    root_scores: Tuple[RootScore, ...] = ()
    root_score_nodes = 0
    if (
        margin is not None
        and last_variation
        and last_variation[0] is not None
    ):
        root_scores, root_score_nodes = _search_root_scores_python(
            searcher,
            position,
            len(iterations),
            last_variation[0],
            last_score,
            margin,
            limit,
        )
    return SearchResult(
        last_variation[0] if last_variation else None,
        last_score,
        len(iterations),
        normal_nodes,
        last_variation,
        tuple(iterations),
        root_scores,
        root_score_nodes,
    )


@lru_cache(maxsize=1)
def _load_native_backend():
    try:
        from . import _search_native
    except ImportError:
        return None
    return _search_native


def _resolve_search_backend(backend: Optional[str]) -> str:
    if backend is None:
        backend = os.environ.get("CHINESE_CHESS_SEARCH_BACKEND", "auto")
    if backend not in ("auto", "python", "native"):
        raise ValueError("search backend must be auto, python, or native")
    return backend


def _native_unsupported_reason(
    *,
    evaluator: Evaluator,
) -> Optional[str]:
    if evaluator is BASELINE_EVALUATOR or isinstance(evaluator, NNUEEvaluator):
        return None
    return "non-baseline evaluators"


def _native_nnue_arguments(evaluator: Evaluator) -> Optional[Tuple]:
    if not isinstance(evaluator, NNUEEvaluator):
        return None
    model = evaluator.model
    buffers = tuple(
        np.ascontiguousarray(getattr(model, name), dtype=np.float32).reshape(-1)
        for name in PARAMETER_NAMES
    )
    return (
        model.feature_width,
        model.hidden1_width,
        model.hidden2_width,
    ) + buffers + (
        model.feature_version,
        model.relation_features,
    )


def native_search_available() -> bool:
    return _load_native_backend() is not None


@lru_cache(maxsize=1)
def _native_supports_mate_policy(native) -> bool:
    try:
        parameters = inspect.signature(native.search_native).parameters
    except (TypeError, ValueError):
        return False
    return "mate_policy" in parameters


def _evaluator_identity(evaluator: Evaluator) -> Tuple[type, str]:
    return (type(evaluator), evaluator.identifier)


def _active_transposition_size_log(
    max_depth: int,
    node_limit: Optional[int],
    capacity_size_log: int,
) -> int:
    if node_limit is not None or max_depth < DEEP_TRANSPOSITION_DEPTH_THRESHOLD:
        target = SHALLOW_TRANSPOSITION_SIZE_LOG
    else:
        target = DEEP_TRANSPOSITION_SIZE_LOG
    return min(target, capacity_size_log)


class Searcher:
    def __init__(
        self,
        evaluator: Evaluator = BASELINE_EVALUATOR,
        backend: Optional[str] = None,
        transposition_size_log: int = DEEP_TRANSPOSITION_SIZE_LOG,
    ) -> None:
        self.evaluator = evaluator
        self.backend = backend
        self._evaluator_identity = _evaluator_identity(evaluator)
        self._native_table = None
        self._active_transposition_size: Optional[int] = None
        self._capacity_size_log = transposition_size_log
        selected = _resolve_search_backend(backend)
        native = _load_native_backend()
        if (
            selected != "python"
            and native is not None
            and _native_unsupported_reason(evaluator=evaluator) is None
            and hasattr(native, "NativeTranspositionTable")
        ):
            self._native_table = native.NativeTranspositionTable(
                transposition_size_log
            )

    @property
    def transposition_size(self) -> Optional[int]:
        if self._native_table is None:
            return None
        return int(self._native_table.size)

    @property
    def transposition_generation(self) -> int:
        if self._native_table is None:
            return 0
        return int(self._native_table.generation)

    @property
    def active_transposition_size(self) -> Optional[int]:
        return self._active_transposition_size

    def clear(self) -> None:
        if self._native_table is not None:
            self._native_table.clear()

    def set_evaluator(self, evaluator: Evaluator) -> None:
        identity = _evaluator_identity(evaluator)
        if self._native_table is not None and (
            identity != self._evaluator_identity
        ):
            self._native_table.clear()
        self.evaluator = evaluator
        self._evaluator_identity = identity

    def search(
        self,
        position: Position,
        max_depth: int = 3,
        deadline: Optional[float] = None,
        stop_requested: Optional[Callable[[], bool]] = None,
        on_iteration: Optional[Callable[[IterationInfo], None]] = None,
        rule_history: Optional[RuleHistory] = None,
        node_limit: Optional[int] = None,
        mate_policy: str = MATE_POLICY_SHORTEST,
        root_score_margin: Optional[int] = None,
        root_score_limit: Optional[int] = DEFAULT_ROOT_SCORE_LIMIT,
    ) -> SearchResult:
        active_size_log = _active_transposition_size_log(
            max_depth,
            node_limit,
            self._capacity_size_log,
        )
        self._active_transposition_size = (
            None
            if self._native_table is None
            else 1 << active_size_log
        )
        return search(
            position,
            max_depth,
            deadline=deadline,
            stop_requested=stop_requested,
            on_iteration=on_iteration,
            rule_history=rule_history,
            node_limit=node_limit,
            evaluator=self.evaluator,
            backend=self.backend,
            mate_policy=mate_policy,
            transposition_table=self._native_table,
            transposition_size_log=active_size_log,
            root_score_margin=root_score_margin,
            root_score_limit=root_score_limit,
        )


def search(
    position: Position,
    max_depth: int = 3,
    deadline: Optional[float] = None,
    stop_requested: Optional[Callable[[], bool]] = None,
    on_iteration: Optional[Callable[[IterationInfo], None]] = None,
    rule_history: Optional[RuleHistory] = None,
    node_limit: Optional[int] = None,
    evaluator: Evaluator = BASELINE_EVALUATOR,
    backend: Optional[str] = None,
    mate_policy: str = MATE_POLICY_SHORTEST,
    transposition_table: object = None,
    transposition_size_log: Optional[int] = None,
    root_score_margin: Optional[int] = None,
    root_score_limit: Optional[int] = DEFAULT_ROOT_SCORE_LIMIT,
) -> SearchResult:
    if max_depth < 1:
        raise ValueError("max depth must be at least 1")
    if node_limit is not None and node_limit < 1:
        raise ValueError("node limit must be at least 1")
    if mate_policy not in MATE_POLICIES:
        raise ValueError("unknown mate policy: {}".format(mate_policy))
    margin, limit = _validate_root_score_options(
        root_score_margin,
        root_score_limit,
    )

    selected = _resolve_search_backend(backend)
    if selected == "python":
        return _search_python(
            position,
            max_depth,
            deadline,
            stop_requested,
            on_iteration,
            rule_history,
            node_limit,
            evaluator,
            mate_policy,
            margin,
            limit,
        )

    native = _load_native_backend()
    unsupported = _native_unsupported_reason(evaluator=evaluator)
    supports_mate_policy = (
        native is not None and _native_supports_mate_policy(native)
    )
    if selected == "native":
        if native is None:
            raise RuntimeError(
                "native search backend is not built; use backend='python' "
                "or build the optional extension"
            )
        if unsupported is not None:
            raise RuntimeError(
                "native search backend does not support {}".format(unsupported)
            )
    elif native is None or unsupported is not None:
        return _search_python(
            position,
            max_depth,
            deadline,
            stop_requested,
            on_iteration,
            rule_history,
            node_limit,
            evaluator,
            mate_policy,
            margin,
            limit,
        )

    if not supports_mate_policy:
        if margin is not None:
            raise RuntimeError(
                "native search backend does not support root scores"
            )
        return _search_native_legacy(
            native,
            position,
            max_depth,
            rule_history,
            node_limit,
            deadline,
            stop_requested,
            on_iteration,
            evaluator,
            mate_policy,
        )

    native_callback = None
    if on_iteration is not None:
        def native_callback(raw):
            depth, score, nodes, variation = raw
            on_iteration(
                IterationInfo(depth, score, nodes, tuple(variation))
            )

    raw = native.search_native(
        position,
        max_depth,
        rule_history,
        node_limit,
        deadline,
        stop_requested,
        native_callback,
        nnue_model=_native_nnue_arguments(evaluator),
        mate_policy=mate_policy,
        transposition_table=transposition_table,
        transposition_size_log=transposition_size_log,
        root_score_margin=margin,
        root_score_limit=limit,
    )
    iterations = tuple(
        IterationInfo(depth, score, nodes, tuple(variation))
        for depth, score, nodes, variation in raw[5]
    )
    root_scores: Tuple[RootScore, ...] = ()
    root_score_nodes = 0
    if margin is not None:
        root_scores = tuple(
            RootScore(move, int(score))
            for move, score in raw[6]
        )
        root_score_nodes = int(raw[7])
    return SearchResult(
        raw[0],
        raw[1],
        raw[2],
        raw[3],
        tuple(raw[4]),
        iterations,
        root_scores,
        root_score_nodes,
    )


def _search_native_legacy(
    native,
    position: Position,
    max_depth: int,
    rule_history: Optional[RuleHistory],
    node_limit: Optional[int],
    deadline: Optional[float],
    stop_requested: Optional[Callable[[], bool]],
    on_iteration: Optional[Callable[[IterationInfo], None]],
    evaluator: Evaluator,
    mate_policy: str,
) -> SearchResult:
    iterations: List[IterationInfo] = []
    shortest_win: Optional[int] = None

    def legacy_callback(raw) -> None:
        nonlocal shortest_win
        depth, score, nodes, variation = raw
        info = IterationInfo(depth, score, nodes, tuple(variation))
        iterations.append(info)
        if on_iteration is not None:
            on_iteration(info)
        mate_plies = info.mate_plies
        if mate_policy == MATE_POLICY_FIRST and mate_plies is not None:
            raise _StopNativeSearch
        shortest_win = (
            mate_plies
            if mate_policy == MATE_POLICY_SHORTEST
            and mate_plies is not None
            and score > 0
            else None
        )
        if (
            mate_policy == MATE_POLICY_SHORTEST
            and shortest_win is not None
            and depth + 1 >= shortest_win
        ):
            raise _StopNativeSearch

    try:
        raw = native.search_native(
            position,
            max_depth,
            rule_history,
            node_limit,
            deadline,
            stop_requested,
            legacy_callback,
            nnue_model=_native_nnue_arguments(evaluator),
        )
    except _StopNativeSearch:
        last = iterations[-1]
        return SearchResult(
            last.principal_variation[0] if last.principal_variation else None,
            last.score,
            len(iterations),
            sum(item.nodes for item in iterations),
            last.principal_variation,
            tuple(iterations),
        )

    return SearchResult(
        raw[0],
        raw[1],
        raw[2],
        raw[3],
        tuple(raw[4]),
        tuple(iterations),
    )


def _variation_text(variation: Sequence[Move]) -> str:
    return " ".join(move.coordinate() for move in variation)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chinese chess search")
    parser.add_argument("--fen", default=START_FEN, help="position in FEN")
    parser.add_argument("--depth", type=int, default=3, help="maximum depth")
    parser.add_argument(
        "--backend",
        choices=("auto", "python", "native"),
        default=None,
        help="search implementation",
    )
    parser.add_argument(
        "--mate-policy",
        choices=MATE_POLICIES,
        default=MATE_POLICY_SHORTEST,
        help="stop at the first decisive result or keep seeking a shorter one",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        position = Position.from_fen(args.fen)
        started = time.perf_counter()
        result = search(
            position,
            args.depth,
            backend=args.backend,
            mate_policy=args.mate_policy,
        )
    except ValueError as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 2

    for info in result.iterations:
        print(
            "info depth {} score {} nodes {} pv {}".format(
                info.depth,
                info.score,
                info.nodes,
                _variation_text(info.principal_variation),
            )
        )
    if result.best_move is None:
        print("bestmove none")
    else:
        print("bestmove {}".format(result.best_move.coordinate()))
    print("time: {:.3f} s".format(time.perf_counter() - started))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
