from __future__ import annotations

from typing import NamedTuple, Optional, Tuple

from chinese_chess.core.position import Move

MATE_SCORE = 1_000_000

INFINITY = 2_000_000

STRATEGY_WIN_SCORE = 900_000

STRATEGY_LOSS_SCORE = -STRATEGY_WIN_SCORE

RESOLUTION_STRATEGY = "strategy"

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

class SearchResult(NamedTuple):
    best_move: Optional[Move]
    score: int
    depth: int
    nodes: int
    principal_variation: Tuple[Move, ...]
    iterations: Tuple[IterationInfo, ...]

    @property
    def mate_plies(self) -> Optional[int]:
        return mate_distance(self.score)


__all__ = ['MATE_SCORE', 'INFINITY', 'STRATEGY_WIN_SCORE', 'STRATEGY_LOSS_SCORE', 'RESOLUTION_STRATEGY', 'STOP_CHECK_INTERVAL', 'MAX_HISTORY_SCORE', 'ROOT_MOVE_BONUS', 'CAPTURE_BONUS', 'KILLER_BONUS', 'TT_MOVE_BONUS', 'MAX_QUIESCENCE_PLY', 'NULL_MOVE_MIN_DEPTH', 'NULL_MOVE_REDUCTION', 'MAX_EXTENSIONS_PER_LINE', 'LATE_MOVE_REDUCTION_MIN_DEPTH', 'LATE_MOVE_REDUCTION_MIN_INDEX', 'LATE_MOVE_REDUCTION_PLIES', 'TRANSPOSITION_TABLE_SIZE', 'SHALLOW_TRANSPOSITION_SIZE_LOG', 'DEEP_TRANSPOSITION_SIZE_LOG', 'DEEP_TRANSPOSITION_DEPTH_THRESHOLD', 'MATE_DISTANCE_THRESHOLD', 'TT_EXACT', 'TT_LOWER', 'TT_UPPER', 'MATE_POLICY_FIRST', 'MATE_POLICY_SHORTEST', 'MATE_POLICIES', 'mate_distance', 'IterationInfo', 'SearchResult']
