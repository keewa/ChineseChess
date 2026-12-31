from __future__ import annotations

import threading
from typing import Callable, List, Optional, Tuple

from chinese_chess.core import layout as L
from chinese_chess.core.evaluation import BASELINE_EVALUATOR, Evaluator, evaluate_for_side
from chinese_chess.endgame import tablebase
from chinese_chess.core.position import Position
from chinese_chess.core.rules import RuleHistory
from .native_backend import _load_native_backend, _native_nnue_arguments, _native_supports_mate_policy, _native_unsupported_reason, _resolve_search_backend, _search_native_legacy
from .python_backend import _search_python
from .results import *

ENDGAME_EXTENSION_MAX_PIECES = 6
ENDGAME_EXTENSION_DEPTH = 4


def _endgame_depth_bonus(position: Position) -> int:
    if tablebase.probe(position) is not None:
        return 0
    total = sum(mask.bit_count() for mask in position.pieces)
    if total > ENDGAME_EXTENSION_MAX_PIECES:
        return 0
    for color in (L.RED, L.BLACK):
        base = color * L.PIECES_PER_SIDE
        for piece_type in (L.ROOK, L.HORSE, L.CANNON):
            if position.pieces[base + piece_type]:
                return 0
    return ENDGAME_EXTENSION_DEPTH


def _evaluator_identity(evaluator: Evaluator) -> Tuple[type, str]:
    return (type(evaluator), evaluator.identifier)

class Searcher:
    def __init__(
        self,
        evaluator: Evaluator = BASELINE_EVALUATOR,
        backend: Optional[str] = None,
        transposition_size_log: int = DEEP_TRANSPOSITION_SIZE_LOG,
        natural_limit_enabled: bool = True,
        threads: int = 1,
        share_transposition: bool = False,
        active_transposition_size_log: Optional[int] = None,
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
        self.share_transposition = bool(share_transposition)
        self.active_transposition_size_log_override = (
            active_transposition_size_log
        )
        self._evaluator_identity = _evaluator_identity(evaluator)
        self._native_backend = None
        self._tables: List[object] = []
        self._native_table = None
        self._parallel_tables = ()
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
            self._native_backend = native
            table_count = (
                threads
                if threads > 1 or self.share_transposition
                else 1
            )
            self._ensure_tables(table_count)

    def _ensure_tables(self, count: int) -> None:
        native = self._native_backend
        if native is None:
            return
        while len(self._tables) < count:
            self._tables.append(
                native.NativeTranspositionTable(
                    self._capacity_size_log,
                    shared=self.share_transposition,
                )
            )
        self._native_table = self._tables[0] if self._tables else None
        self._parallel_tables = tuple(self._tables)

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
        for table in self._tables:
            table.clear()

    def set_evaluator(self, evaluator: Evaluator) -> None:
        identity = _evaluator_identity(evaluator)
        if identity != self._evaluator_identity:
            for table in self._tables:
                table.clear()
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
        shared_bound = native.NativeRootBound(-INFINITY)
        worker_count = min(self.threads, len(moves))
        self._ensure_tables(worker_count)
        groups = tuple(
            moves[index::worker_count]
            for index in range(worker_count)
        )
        ready = threading.Barrier(worker_count + 1)
        start = threading.Event()
        results = [None] * worker_count
        profiles = [None] * worker_count
        errors = []
        done = [False] * worker_count
        reports_by_depth = {}
        iterations: List[IterationInfo] = []
        best_mate: Optional[IterationInfo] = None
        report_lock = threading.Lock()

        def report_key(info: IterationInfo):
            return (
                info.score,
                tuple(
                    move.coordinate()
                    for move in info.principal_variation
                ),
            )

        def publish_ready_locked() -> None:
            nonlocal best_mate
            while True:
                depth = len(iterations) + 1
                reports = reports_by_depth.get(depth)
                if not reports:
                    return
                finished_without_report = sum(
                    1
                    for index in range(worker_count)
                    if done[index] and index not in reports
                )
                if (
                    len(reports) + finished_without_report
                    < worker_count
                ):
                    return
                candidates = list(reports.values())
                if best_mate is not None:
                    candidates.append(best_mate)
                best_report = max(candidates, key=report_key)
                for info in reports.values():
                    if abs(info.score) < MATE_DISTANCE_THRESHOLD:
                        continue
                    if (
                        best_mate is None
                        or report_key(info) > report_key(best_mate)
                    ):
                        best_mate = info
                aggregate = IterationInfo(
                    depth,
                    best_report.score,
                    sum(info.nodes for info in reports.values()),
                    best_report.principal_variation,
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
                peer_options = {}
                share_peers = (
                    self.share_transposition
                    and 1 < worker_count <= 32
                )
                if share_peers:
                    peer_options["peer_transposition_tables"] = tuple(
                        self._tables[
                            (index + offset) % worker_count
                        ]
                        for offset in range(1, worker_count)
                    )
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
                    transposition_table=self._tables[index],
                    transposition_size_log=active_size_log,
                    natural_limit_enabled=self.natural_limit_enabled,
                    root_moves=groups[index],
                    root_bound=shared_bound,
                    profile_root=True,
                    publish_versions=share_peers,
                    **peer_options,
                )
                results[index] = raw
                profiles[index] = raw[6]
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

        improved = [
            raw for raw, profile in zip(results, profiles)
            if profile is not None and profile["root_improved"]
        ]
        completed = [raw for raw in results if raw is not None]
        if improved:
            best = max(improved, key=lambda raw: (raw[1], raw[2]))
        elif completed:
            best = max(completed, key=lambda raw: (raw[1], raw[2]))
        else:
            raise RuntimeError("parallel search completed without a result")
        completed_depth = max(raw[2] for raw in completed)
        return SearchResult(
            best[0],
            best[1],
            completed_depth,
            sum(raw[3] for raw in results if raw is not None),
            tuple(best[4]),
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
        if self.threads > 1 and deadline is None and node_limit is None:
            if self._native_backend is not None:
                return self._search_parallel(
                    position,
                    max_depth + _endgame_depth_bonus(position),
                    rule_history,
                    mate_policy,
                    active_size_log,
                    stop_requested,
                    on_iteration,
                )
            raise RuntimeError("native parallel search is unavailable")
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
    share_transposition: bool = False,
    active_transposition_size_log: Optional[int] = None,
) -> SearchResult:
    if max_depth < 1:
        raise ValueError("max depth must be at least 1")
    if node_limit is not None and node_limit < 1:
        raise ValueError("node limit must be at least 1")
    if mate_policy not in MATE_POLICIES:
        raise ValueError("unknown mate policy: {}".format(mate_policy))
    if threads == 1:
        max_depth += _endgame_depth_bonus(position)
    if threads != 1:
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
            share_transposition=share_transposition,
            active_transposition_size_log=active_transposition_size_log,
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
    share_transposition: bool = False,
    active_transposition_size_log: Optional[int] = None,
) -> SearchResult:
    result = _search_impl(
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
        share_transposition,
        active_transposition_size_log,
    )
    value = tablebase.probe(position)
    if value is None:
        return result
    if value == tablebase.ATTACKER_WIN and result.mate_plies is not None:
        attacker = tablebase.attacker_color(position)
        if attacker is not None:
            attacker_score = (
                result.score if position.side == attacker else -result.score
            )
            if attacker_score >= MATE_DISTANCE_THRESHOLD:
                return result
    override = tablebase.optimal_root_move(position)
    if override is None or result.best_move == override:
        return result
    child = Position.from_fen(position.fen())
    child.push(override)
    score = -evaluate_for_side(child)
    return SearchResult(
        override,
        score,
        result.depth,
        result.nodes,
        (override,),
        result.iterations,
    )
