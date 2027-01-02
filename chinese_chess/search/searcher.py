from __future__ import annotations

import threading
from typing import Callable, List, Optional, Tuple

from chinese_chess.core import layout as L
from chinese_chess.core.evaluation import BASELINE_EVALUATOR, Evaluator
from chinese_chess.endgame import strategy_cards
from chinese_chess.endgame.extensions import required_depth_for_material
from chinese_chess.core.position import Position
from chinese_chess.core.rules import (
    SEARCH_REPETITION_LIMIT,
    RuleHistory,
    has_closed_long_check_cycle,
    judge_simplified_rules,
)
from .native_backend import (
    _load_native_backend,
    _native_nnue_arguments,
    _native_strategy_cards,
    _native_supports_mate_policy,
    _native_unsupported_reason,
    _resolve_search_backend,
    _search_native_legacy,
)
from .python_backend import _search_python
from .results import *

ENDGAME_EXTENSION_MAX_PIECES = 6
ENDGAME_MINIMUM_DEPTH = 12


def _endgame_effective_depth(position: Position, requested_depth: int) -> int:
    if strategy_cards.has_card(position):
        return requested_depth
    required = required_depth_for_material(position)
    if required:
        return max(requested_depth, required)
    total = sum(mask.bit_count() for mask in position.pieces)
    if total > ENDGAME_EXTENSION_MAX_PIECES:
        return requested_depth
    for color in (L.RED, L.BLACK):
        base = color * L.PIECES_PER_SIDE
        for piece_type in (L.ROOK, L.HORSE, L.CANNON):
            if position.pieces[base + piece_type]:
                return requested_depth
    return max(requested_depth, ENDGAME_MINIMUM_DEPTH)


def _evaluator_identity(evaluator: Evaluator) -> Tuple[type, str]:
    return (type(evaluator), evaluator.identifier)


def _strategy_card_result(
    position: Position,
    max_depth: int,
    rule_history: Optional[RuleHistory],
    natural_limit_enabled: bool,
) -> Optional[SearchResult]:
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
    if rule_history is not None:
        child = Position.from_fen(position.fen())
        child_history = rule_history.copy()
        captured = child.piece_at(move.to_square)
        child.push(move)
        child_history.record_move(child, move, captured)
        decision = judge_simplified_rules(
            child,
            child_history,
            SEARCH_REPETITION_LIMIT,
            natural_limit_enabled=natural_limit_enabled,
        )
        if decision is not None:
            if decision.loser is None:
                score = 0
            elif decision.loser == position.side:
                score = -MATE_SCORE + 1
            else:
                score = MATE_SCORE - 1
    return SearchResult(
        move,
        score,
        max_depth,
        0,
        (move,),
        (),
    )


class Searcher:
    def __init__(
        self,
        evaluator: Evaluator = BASELINE_EVALUATOR,
        backend: Optional[str] = None,
        transposition_size_log: int = DEEP_TRANSPOSITION_SIZE_LOG,
        natural_limit_enabled: bool = True,
        threads: int = 1,
        active_transposition_size_log: Optional[int] = None,
        avoid_repetition: bool = False,
    ) -> None:
        if threads < 1:
            raise ValueError("threads must be at least 1")
        if active_transposition_size_log is not None and not (
            1 <= active_transposition_size_log <= transposition_size_log
        ):
            raise ValueError(
                "active transposition size log must be between 1 and {}".format(
                    transposition_size_log
                )
            )
        self.evaluator = evaluator
        self.natural_limit_enabled = natural_limit_enabled
        self.backend = backend
        self.threads = threads
        self.avoid_repetition = avoid_repetition
        self.active_transposition_size_log_override = (
            active_transposition_size_log
        )
        self._evaluator_identity = _evaluator_identity(evaluator)
        self._native_backend = None
        self._native_table = None
        self._active_transposition_size: Optional[int] = None
        self._strict_check_repetitions = False
        self._capacity_size_log = transposition_size_log
        selected = _resolve_search_backend(backend)
        native = _load_native_backend()
        if (
            selected != "python"
            and native is not None
            and _native_unsupported_reason(evaluator=evaluator) is None
            and hasattr(native, "NativeTranspositionTable")
        ):
            self._native_backend = native
            self._native_table = native.NativeTranspositionTable(
                self._capacity_size_log
            )

    def set_threads(self, threads: int) -> None:
        if threads < 1:
            raise ValueError("threads must be at least 1")
        self.threads = threads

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

    @property
    def transposition_capacity_size_log(self) -> int:
        return self._capacity_size_log

    def clear(self) -> None:
        if self._native_table is not None:
            self._native_table.clear()
        self._strict_check_repetitions = False

    def set_evaluator(self, evaluator: Evaluator) -> None:
        identity = _evaluator_identity(evaluator)
        if (
            identity != self._evaluator_identity
            and self._native_table is not None
        ):
            self._native_table.clear()
        self.evaluator = evaluator
        self._evaluator_identity = identity

    def _search_parallel(
        self,
        position: Position,
        max_depth: int,
        rule_history: Optional[RuleHistory],
        mate_policy: str,
        active_size_log: int,
        stop_requested: Optional[Callable[[], bool]],
        on_iteration: Optional[Callable[[IterationInfo], None]],
        strict_check_repetitions: bool = False,
    ) -> SearchResult:
        native = self._native_backend
        if native is None:
            raise RuntimeError("native parallel search is unavailable")
        moves = tuple(position.legal_moves())
        if not moves:
            return _search_python(
                position,
                max_depth,
                None,
                None,
                None,
                rule_history,
                None,
                self.evaluator,
                mate_policy,
                self.natural_limit_enabled,
            )

        self._active_transposition_size = 1 << active_size_log
        worker_count = self.threads
        self._native_table.begin_search()
        stop_signal = native.NativeStopSignal()
        ready = threading.Barrier(worker_count + 1)
        start = threading.Event()
        results = [None] * worker_count
        errors = []
        done = [False] * worker_count
        reports_by_depth = {}
        iterations: List[IterationInfo] = []
        report_lock = threading.Lock()

        def helper_reports_depth(index: int, depth: int) -> bool:
            if index == 0 or depth == max_depth:
                return True
            return (depth + index) % worker_count != 0

        def publish_ready_locked() -> None:
            while True:
                depth = len(iterations) + 1
                reports = reports_by_depth.get(depth)
                if not reports or 0 not in reports:
                    return
                finished_without_report = sum(
                    1
                    for index in range(worker_count)
                    if index not in reports
                    and (
                        done[index]
                        or not helper_reports_depth(index, depth)
                    )
                )
                if (
                    len(reports) + finished_without_report
                    < worker_count
                ):
                    return
                main_report = reports[0]
                aggregate = IterationInfo(
                    depth,
                    main_report.score,
                    sum(info.nodes for info in reports.values()),
                    main_report.principal_variation,
                )
                iterations.append(aggregate)
                if on_iteration is not None:
                    on_iteration(aggregate)

        def report_iteration(index: int, raw: object) -> None:
            depth, score, nodes, variation = raw
            info = IterationInfo(
                int(depth),
                int(score),
                int(nodes),
                tuple(variation),
            )
            with report_lock:
                reports_by_depth.setdefault(depth, {})[index] = info
                publish_ready_locked()

        def worker(index: int) -> None:
            try:
                ready.wait()
                start.wait()
                raw = native.search_native(
                    position,
                    max_depth,
                    rule_history,
                    None,
                    None,
                    stop_requested,
                    lambda info: report_iteration(index, info),
                    nnue_model=_native_nnue_arguments(self.evaluator),
                    mate_policy=mate_policy,
                    transposition_table=self._native_table,
                    transposition_size_log=active_size_log,
                    natural_limit_enabled=self.natural_limit_enabled,
                    advance_tt_generation=False,
                    iteration_skip_mod=(
                        worker_count if index != 0 else 0
                    ),
                    iteration_skip_phase=index,
                    stop_signal=(
                        stop_signal if index != 0 else None
                    ),
                    strategy_cards=_native_strategy_cards(),
                    concurrent_table=True,
                    strict_check_repetitions=strict_check_repetitions,
                )
                results[index] = raw
                if index == 0:
                    stop_signal.request()
            except BaseException as exc:
                errors.append(exc)
                ready.abort()
            finally:
                with report_lock:
                    done[index] = True
                    publish_ready_locked()

        workers = [
            threading.Thread(target=worker, args=(index,))
            for index in range(worker_count)
        ]
        for thread in workers:
            thread.start()
        ready.wait()
        start.set()
        for thread in workers:
            thread.join()
        if errors:
            raise RuntimeError("parallel search failed") from errors[0]

        official = results[0]
        if official is None:
            raise RuntimeError("parallel search completed without a result")
        return SearchResult(
            official[0],
            int(official[1]),
            int(official[2]),
            sum(raw[3] for raw in results if raw is not None),
            tuple(official[4]),
            tuple(iterations),
        )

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
        active_transposition_size_log: Optional[int] = None,
    ) -> SearchResult:
        if max_depth < 1:
            raise ValueError("max depth must be at least 1")
        if mate_policy not in MATE_POLICIES:
            raise ValueError("unknown mate policy: {}".format(mate_policy))
        active_size_log = active_transposition_size_log
        if active_size_log is None:
            active_size_log = self.active_transposition_size_log_override
        if active_size_log is None:
            active_size_log = self._capacity_size_log
        if not (1 <= active_size_log <= self._capacity_size_log):
            raise ValueError(
                "active transposition size log must be between 1 and {}".format(
                    self._capacity_size_log
                )
            )
        card_result = _strategy_card_result(
            position,
            max_depth,
            rule_history,
            self.natural_limit_enabled,
        )
        if card_result is not None:
            return card_result
        strict_check_repetitions = (
            self.avoid_repetition
            and rule_history is not None
            and has_closed_long_check_cycle(rule_history)
        )
        if strict_check_repetitions != self._strict_check_repetitions:
            if self._native_table is not None:
                self._native_table.clear()
            self._strict_check_repetitions = strict_check_repetitions

        if self.threads > 1 and deadline is None and node_limit is None:
            if self._native_backend is None:
                raise RuntimeError("native parallel search is unavailable")
            return self._search_parallel(
                position,
                _endgame_effective_depth(position, max_depth),
                rule_history,
                mate_policy,
                active_size_log,
                stop_requested,
                on_iteration,
                strict_check_repetitions=strict_check_repetitions,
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
            natural_limit_enabled=self.natural_limit_enabled,
            avoid_repetition=strict_check_repetitions,
        )

def _search_impl(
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
    natural_limit_enabled: bool = True,
    threads: int = 1,
    active_transposition_size_log: Optional[int] = None,
    use_strategy_cards: bool = True,
    avoid_repetition: bool = False,
) -> SearchResult:
    if max_depth < 1:
        raise ValueError("max depth must be at least 1")
    if node_limit is not None and node_limit < 1:
        raise ValueError("node limit must be at least 1")
    if mate_policy not in MATE_POLICIES:
        raise ValueError("unknown mate policy: {}".format(mate_policy))
    if use_strategy_cards:
        card_result = _strategy_card_result(
            position,
            max_depth,
            rule_history,
            natural_limit_enabled,
        )
        if card_result is not None:
            return card_result
    if threads == 1:
        max_depth = _endgame_effective_depth(position, max_depth)
    if threads != 1:
        if not use_strategy_cards:
            raise ValueError(
                "disabling strategy cards requires one search thread"
            )
        if transposition_table is not None:
            raise ValueError(
                "a custom transposition table requires a Searcher"
            )
        return Searcher(
            evaluator=evaluator,
            backend=backend,
            transposition_size_log=(
                DEEP_TRANSPOSITION_SIZE_LOG
                if transposition_size_log is None
                else transposition_size_log
            ),
            natural_limit_enabled=natural_limit_enabled,
            threads=threads,
            active_transposition_size_log=active_transposition_size_log,
            avoid_repetition=avoid_repetition,
        ).search(
            position,
            max_depth,
            deadline=deadline,
            stop_requested=stop_requested,
            on_iteration=on_iteration,
            rule_history=rule_history,
            node_limit=node_limit,
            mate_policy=mate_policy,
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
            natural_limit_enabled,
            use_strategy_cards,
            strict_check_repetitions=avoid_repetition,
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
            natural_limit_enabled,
            use_strategy_cards,
            strict_check_repetitions=avoid_repetition,
        )

    if not supports_mate_policy:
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
            natural_limit_enabled,
            use_strategy_cards,
            strict_check_repetitions=avoid_repetition,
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
        natural_limit_enabled=natural_limit_enabled,
        strategy_cards=(
            _native_strategy_cards() if use_strategy_cards else None
        ),
        **(
            {"strict_check_repetitions": True}
            if avoid_repetition
            else {}
        ),
    )
    iterations = tuple(
        IterationInfo(depth, score, nodes, tuple(variation))
        for depth, score, nodes, variation in raw[5]
    )
    return SearchResult(
        raw[0],
        raw[1],
        raw[2],
        raw[3],
        tuple(raw[4]),
        iterations,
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
    natural_limit_enabled: bool = True,
    threads: int = 1,
    active_transposition_size_log: Optional[int] = None,
    use_strategy_cards: bool = True,
    avoid_repetition: bool = False,
) -> SearchResult:
    strict_check_repetitions = (
        avoid_repetition
        and rule_history is not None
        and has_closed_long_check_cycle(rule_history)
    )
    return _search_impl(
        position,
        max_depth,
        deadline,
        stop_requested,
        on_iteration,
        rule_history,
        node_limit,
        evaluator,
        backend,
        mate_policy,
        transposition_table,
        transposition_size_log,
        natural_limit_enabled,
        threads,
        active_transposition_size_log,
        use_strategy_cards,
        avoid_repetition=strict_check_repetitions,
    )
