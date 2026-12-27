from __future__ import annotations

from typing import Callable, Optional, Tuple

from chinese_chess.core.evaluation import BASELINE_EVALUATOR, Evaluator
from chinese_chess.core.position import Position
from chinese_chess.core.rules import RuleHistory
from .native_backend import _load_native_backend, _native_nnue_arguments, _native_supports_mate_policy, _native_unsupported_reason, _resolve_search_backend, _search_native_legacy
from .python_backend import _search_python
from .results import *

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
        natural_limit_enabled: bool = True,
    ) -> None:
        self.evaluator = evaluator
        self.natural_limit_enabled = natural_limit_enabled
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
) -> SearchResult:
    if max_depth < 1:
        raise ValueError("max depth must be at least 1")
    if node_limit is not None and node_limit < 1:
        raise ValueError("node limit must be at least 1")
    if mate_policy not in MATE_POLICIES:
        raise ValueError("unknown mate policy: {}".format(mate_policy))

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

