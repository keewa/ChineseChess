from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .results import (
    DEEP_TRANSPOSITION_DEPTH_THRESHOLD,
    DEEP_TRANSPOSITION_SIZE_LOG,
    SHALLOW_TRANSPOSITION_SIZE_LOG,
)


@dataclass(frozen=True)
class TranspositionSizePolicy:
    shallow_size_log: int = SHALLOW_TRANSPOSITION_SIZE_LOG
    deep_size_log: int = DEEP_TRANSPOSITION_SIZE_LOG
    deep_depth_threshold: int = DEEP_TRANSPOSITION_DEPTH_THRESHOLD
    node_limited_size_log: int = SHALLOW_TRANSPOSITION_SIZE_LOG

    def __post_init__(self) -> None:
        if min(
            self.shallow_size_log,
            self.deep_size_log,
            self.deep_depth_threshold,
            self.node_limited_size_log,
        ) < 1:
            raise ValueError("transposition size policy values must be positive")

    def select(
        self,
        max_depth: int,
        node_limit: Optional[int],
        capacity_size_log: int,
    ) -> int:
        if node_limit is not None:
            target = self.node_limited_size_log
        elif max_depth < self.deep_depth_threshold:
            target = self.shallow_size_log
        else:
            target = self.deep_size_log
        return min(target, capacity_size_log)


DEFAULT_TRANSPOSITION_SIZE_POLICY = TranspositionSizePolicy()
