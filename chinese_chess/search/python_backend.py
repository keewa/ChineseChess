from __future__ import annotations

import time
from typing import Callable, List, NamedTuple, Optional, Sequence, Tuple

from chinese_chess.core.evaluation import BASELINE_EVALUATOR, PIECE_VALUES, EvaluationContext, Evaluator, evaluate_for_side
from chinese_chess.core.layout import CANNON, HORSE, PIECES_PER_SIDE, ROOK, SQUARE_COUNT
from chinese_chess.core.position import Move, Position
from chinese_chess.endgame import strategy_cards
from chinese_chess.core.rules import (
    RULE_CRITICAL_PLIES,
    SEARCH_REPETITION_LIMIT,
    PositionKey,
    RuleHistory,
    judge_simplified_rules,
    latest_closed_long_check_loser,
)
from .results import *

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
    rule_dependent: bool = False

class _Search:
    def __init__(
        self,
        deadline: Optional[float] = None,
        stop_requested: Optional[Callable[[], bool]] = None,
        rule_history: Optional[RuleHistory] = None,
        node_limit: Optional[int] = None,
        evaluator: Evaluator = BASELINE_EVALUATOR,
        position: Optional[Position] = None,
        natural_limit_enabled: bool = True,
        strategy_cards_enabled: bool = True,
        strict_check_repetitions: bool = False,
    ) -> None:
        self.nodes = 0
        self.deadline = deadline
        self.stop_requested = stop_requested
        self.rule_history = rule_history
        self.node_limit = node_limit
        self.evaluator = evaluator
        self.natural_limit_enabled = natural_limit_enabled
        self.strategy_cards_enabled = strategy_cards_enabled
        self.strict_check_repetitions = strict_check_repetitions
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
        self.last_tainted = False
        self.rule_involved = False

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
            self.natural_limit_enabled
            and self.rule_history is not None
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
        rule_dependent: bool = False,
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
            rule_dependent,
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
            natural_limit_enabled=self.natural_limit_enabled,
        )
        if decision is not None:
            if decision.loser is None:
                return 0, ()
            if decision.loser == position.side:
                return -MATE_SCORE + ply, ()
            return MATE_SCORE - ply, ()
        if self.strict_check_repetitions:
            loser = latest_closed_long_check_loser(self.rule_history)
            if loser is not None:
                if loser == position.side:
                    return -MATE_SCORE + ply, ()
                return MATE_SCORE - ply, ()
        return None

    def _strategy_card_result(
        self,
        position: Position,
        ply: int,
    ) -> Optional[Tuple[int, Tuple[Move, ...]]]:
        self.last_tainted = False
        if not self.strategy_cards_enabled:
            return None
        entry = strategy_cards.card(position)
        if entry is None:
            return None
        move, result = entry
        score = (
            STRATEGY_WIN_SCORE
            if result > 0
            else STRATEGY_LOSS_SCORE
            if result < 0
            else 0
        )
        if self.rule_history is not None:
            child = Position.from_fen(position.fen())
            history = self.rule_history.copy()
            captured = child.piece_at(move.to_square)
            child.push(move)
            history.record_move(child, move, captured)
            decision = judge_simplified_rules(
                child,
                history,
                SEARCH_REPETITION_LIMIT,
                natural_limit_enabled=self.natural_limit_enabled,
            )
            if decision is not None:
                self.last_tainted = True
                self.rule_involved = True
                if decision.loser is None:
                    score = 0
                elif decision.loser == position.side:
                    score = -MATE_SCORE + ply + 1
                else:
                    score = MATE_SCORE - ply - 1
        return score, (move,)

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
        self.last_tainted = False
        rule_result = self._rule_result(position, ply)
        if rule_result is not None:
            self.last_tainted = True
            self.rule_involved = True
            return rule_result
        card_result = self._strategy_card_result(position, ply)
        if card_result is not None:
            return card_result
        path_repeated = (
            ply > 0
            and self.rule_history is not None
            and self.rule_history.occurrence_count() >= 2
        )
        node_tainted = self.rule_involved and path_repeated
        if depth == 0:
            score, variation = self.quiescence(
                position,
                alpha,
                beta,
                ply,
            )
            if node_tainted:
                self.last_tainted = True
            return score, variation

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
            and not node_tainted
            and not entry.rule_dependent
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
            self.last_tainted = node_tainted
            return -MATE_SCORE + ply, ()

        if self.can_null_move(
            position,
            depth,
            beta,
            previous_was_null,
        ):
            if not self.has_legal_move(position, moves):
                self.last_tainted = node_tainted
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
            if self.last_tainted:
                node_tainted = True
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
                    rule_dependent=node_tainted,
                )
                self.last_tainted = node_tainted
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
                    if self.last_tainted:
                        node_tainted = True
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
                        if self.last_tainted:
                            node_tainted = True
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
                    if self.last_tainted:
                        node_tainted = True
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
                    if self.last_tainted:
                        node_tainted = True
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
                        if self.last_tainted:
                            node_tainted = True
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
            self.last_tainted = node_tainted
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
            rule_dependent=node_tainted,
        )
        self.last_tainted = node_tainted
        return best_score, best_variation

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
    natural_limit_enabled: bool = True,
    strategy_cards_enabled: bool = True,
    strict_check_repetitions: bool = False,
) -> SearchResult:
    if max_depth < 1:
        raise ValueError("max depth must be at least 1")
    if node_limit is not None and node_limit < 1:
        raise ValueError("node limit must be at least 1")
    if mate_policy not in MATE_POLICIES:
        raise ValueError("unknown mate policy: {}".format(mate_policy))

    root_moves = list(position.legal_moves())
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
        natural_limit_enabled=natural_limit_enabled,
        strategy_cards_enabled=strategy_cards_enabled,
        strict_check_repetitions=strict_check_repetitions,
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

    return SearchResult(
        last_variation[0] if last_variation else None,
        last_score,
        len(iterations),
        searcher.nodes,
        last_variation,
        tuple(iterations),
    )

