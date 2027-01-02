from __future__ import annotations

import inspect
import os
from functools import lru_cache
from typing import Callable, List, Optional, Tuple

import numpy as np

from chinese_chess.core.evaluation import BASELINE_EVALUATOR, Evaluator
from ..nnue import NNUEEvaluator
from ..nnue.model import PARAMETER_NAMES
from chinese_chess.core.position import Position
from chinese_chess.core.rules import RuleHistory
from .results import *

@lru_cache(maxsize=1)
def _load_native_backend():
    try:
        from ..native import _core
    except ImportError:
        return None
    return _core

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


@lru_cache(maxsize=1)
def _native_supports_strategy_cards(native) -> bool:
    try:
        parameters = inspect.signature(native.search_native).parameters
    except (TypeError, ValueError):
        return False
    return "strategy_cards" in parameters


@lru_cache(maxsize=1)
def _native_strategy_cards():
    native = _load_native_backend()
    if native is None or not _native_supports_strategy_cards(native):
        return None
    from ..endgame import strategy_cards

    return native.NativeStrategyCards(
        strategy_cards.native_entries(),
        strategy_cards.native_max_pieces(),
        strategy_cards.native_max_major(),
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
    natural_limit_enabled: bool = True,
    use_strategy_cards: bool = True,
    strict_check_repetitions: bool = False,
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

    native_kwargs = {"nnue_model": _native_nnue_arguments(evaluator)}
    if "natural_limit_enabled" in inspect.signature(native.search_native).parameters:
        native_kwargs["natural_limit_enabled"] = natural_limit_enabled
    if (
        strict_check_repetitions
        and "strict_check_repetitions"
        in inspect.signature(native.search_native).parameters
    ):
        native_kwargs["strict_check_repetitions"] = True
    if use_strategy_cards and _native_supports_strategy_cards(native):
        native_kwargs["strategy_cards"] = _native_strategy_cards()
    try:
        raw = native.search_native(
            position,
            max_depth,
            rule_history,
            node_limit,
            deadline,
            stop_requested,
            legacy_callback,
            **native_kwargs,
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

