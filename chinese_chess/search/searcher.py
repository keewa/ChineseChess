from __future__ import annotations

import threading
from typing import Callable, Optional, Tuple

from chinese_chess.core.evaluation import BASELINE_EVALUATOR, Evaluator
from chinese_chess.core.position import Position
from chinese_chess.core.rules import RuleHistory
from .native_backend import _load_native_backend, _native_nnue_arguments, _native_supports_mate_policy, _native_unsupported_reason, _resolve_search_backend, _search_native_legacy
from .python_backend import _search_python
from .results import *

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
        self.share_transposition = bool(share_transposition and threads > 1)
        self.active_transposition_size_log_override = (
            active_transposition_size_log
        )
        self._evaluator_identity = _evaluator_identity(evaluator)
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
            if threads == 1:
                self._native_table = native.NativeTranspositionTable(
                    transposition_size_log
                )
            else:
                self._parallel_tables = tuple(
                    native.NativeTranspositionTable(
                        transposition_size_log,
                        shared=self.share_transposition,
                    )
                    for _ in range(threads)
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

    @property
    def transposition_capacity_size_log(self) -> int:
        return self._capacity_size_log

    def clear(self) -> None:
        if self._native_table is not None:
            self._native_table.clear()
        for table in self._parallel_tables:
            table.clear()

    def set_evaluator(self, evaluator: Evaluator) -> None:
        identity = _evaluator_identity(evaluator)
        if self._native_table is not None and (
            identity != self._evaluator_identity
        ):
            self._native_table.clear()
            for table in self._parallel_tables:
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
    ) -> SearchResult:
        native = _load_native_backend()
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
        groups = tuple(
            moves[index::worker_count]
            for index in range(worker_count)
        )
        ready = threading.Barrier(worker_count + 1)
        start = threading.Event()
        results = [None] * worker_count
        profiles = [None] * worker_count
        errors = []

        def worker(index: int) -> None:
            try:
                ready.wait()
                start.wait()
                peer_options = {}
                if self.share_transposition and worker_count > 1:
                    peer_options["peer_transposition_tables"] = tuple(
                        self._parallel_tables[
                            (index + offset) % worker_count
                        ]
                        for offset in range(1, worker_count)
                    )
                raw = native.search_native(
                    position,
                    max_depth,
                    rule_history,
                    nnue_model=_native_nnue_arguments(self.evaluator),
                    mate_policy=mate_policy,
                    transposition_table=self._parallel_tables[index],
                    transposition_size_log=active_size_log,
                    natural_limit_enabled=self.natural_limit_enabled,
                    root_moves=groups[index],
                    root_bound=shared_bound,
                    profile_root=True,
                    publish_versions=(
                        self.share_transposition and worker_count > 1
                    ),
                    **peer_options,
                )
                results[index] = raw
                profiles[index] = raw[6]
            except BaseException as exc:
                errors.append(exc)
                ready.abort()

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
        if not improved:
            raise RuntimeError("parallel search completed without a result")
        best = max(improved, key=lambda raw: raw[1])
        iterations = tuple(
            IterationInfo(depth, score, nodes, tuple(variation))
            for depth, score, nodes, variation in best[5]
        )
        return SearchResult(
            best[0],
            best[1],
            best[2],
            sum(raw[3] for raw in results if raw is not None),
            tuple(best[4]),
            iterations,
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
        if (
            self.threads > 1
            and deadline is None
            and stop_requested is None
            and on_iteration is None
            and node_limit is None
        ):
            if self._parallel_tables:
                return self._search_parallel(
                    position,
                    max_depth,
                    rule_history,
                    mate_policy,
                    active_size_log,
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
    if max_depth < 1:
        raise ValueError("max depth must be at least 1")
    if node_limit is not None and node_limit < 1:
        raise ValueError("node limit must be at least 1")
    if mate_policy not in MATE_POLICIES:
        raise ValueError("unknown mate policy: {}".format(mate_policy))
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

