from __future__ import annotations

import hashlib
import random
from typing import Callable, Mapping, NamedTuple, Optional, Sequence, Tuple

from chinese_chess.core.position import Move, Position, START_FEN
from chinese_chess.core.rules import RuleHistory


DEFAULT_ROOT_PERTURBATION_SEED = 20261224
DEFAULT_ROOT_PERTURBATION_MARGIN_CP = 20
DEFAULT_ROOT_PERTURBATION_START_PLY = 1
DEFAULT_ROOT_PERTURBATION_END_PLY = 6
BOOK_EXIT_ROOT_PERTURBATION_PLIES = 4
ROOT_PERTURBATION_DEPTH = 6
OPENING_SCATTER_MARGIN_CP = 30
OPENING_SCATTER_CANDIDATES = 20
DEFAULT_ROOT_PERTURBATION_CANDIDATES = 8


class RootPerturbationConfig(NamedTuple):
    enabled: bool = False
    seed: int = DEFAULT_ROOT_PERTURBATION_SEED
    score_margin_cp: int = DEFAULT_ROOT_PERTURBATION_MARGIN_CP
    candidate_limit: int = DEFAULT_ROOT_PERTURBATION_CANDIDATES
    start_ply: int = DEFAULT_ROOT_PERTURBATION_START_PLY
    end_ply: int = DEFAULT_ROOT_PERTURBATION_END_PLY
    opening_scatter: bool = True

    def validate(self) -> None:
        if self.score_margin_cp < 0:
            raise ValueError("root perturbation score margin cannot be negative")
        if self.candidate_limit < 1:
            raise ValueError("root perturbation candidate limit must be positive")
        if self.start_ply < 1 or self.end_ply < self.start_ply:
            raise ValueError("root perturbation ply range is invalid")

    def as_dict(self) -> dict:
        self.validate()
        return {
            "enabled": bool(self.enabled),
            "seed": int(self.seed),
            "score_margin_cp": int(self.score_margin_cp),
            "candidate_limit": int(self.candidate_limit),
            "start_ply": int(self.start_ply),
            "end_ply": int(self.end_ply),
            "opening_scatter": bool(self.opening_scatter),
        }

    @classmethod
    def from_dict(cls, value: Optional[Mapping]) -> "RootPerturbationConfig":
        if not value:
            return cls()
        config = cls(
            bool(value.get("enabled", True)),
            int(value.get("seed", DEFAULT_ROOT_PERTURBATION_SEED)),
            int(
                value.get(
                    "score_margin_cp",
                    DEFAULT_ROOT_PERTURBATION_MARGIN_CP,
                )
            ),
            int(
                value.get(
                    "candidate_limit",
                    DEFAULT_ROOT_PERTURBATION_CANDIDATES,
                )
            ),
            int(
                value.get(
                    "start_ply",
                    DEFAULT_ROOT_PERTURBATION_START_PLY,
                )
            ),
            int(
                value.get(
                    "end_ply",
                    DEFAULT_ROOT_PERTURBATION_END_PLY,
                )
            ),
            bool(value.get("opening_scatter", True)),
        )
        config.validate()
        return config


class RootPerturbationEvent(NamedTuple):
    ply: int
    best_move: str
    selected_move: str
    search_score: int
    anchor_score: int
    selected_score: int
    score_gap_cp: int
    roll: float
    candidate_depth: int
    candidate_limit: int
    margin_cp: int
    candidate_source: str
    candidates: Tuple[Tuple[str, int, int], ...] = ()

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)

    def as_dict(self) -> dict:
        return {
            "ply": self.ply,
            "best_move": self.best_move,
            "selected_move": self.selected_move,
            "search_score": self.search_score,
            "anchor_score": self.anchor_score,
            "selected_score": self.selected_score,
            "score_gap_cp": self.score_gap_cp,
            "roll": self.roll,
            "candidate_depth": self.candidate_depth,
            "candidate_limit": self.candidate_limit,
            "margin_cp": self.margin_cp,
            "candidate_source": self.candidate_source,
            "candidate_count": self.candidate_count,
            "changed": self.selected_move != self.best_move,
            "candidates": [
                {
                    "move": move,
                    "score": score,
                    "score_gap_cp": gap,
                }
                for move, score, gap in self.candidates
            ],
        }


class RootPerturbationAudit(NamedTuple):
    seed: int
    events: Tuple[RootPerturbationEvent, ...] = ()

    @property
    def trigger_count(self) -> int:
        return len(self.events)

    def as_dict(self) -> dict:
        return {
            "seed": self.seed,
            "trigger_count": self.trigger_count,
            "events": [event.as_dict() for event in self.events],
        }


ScoreMoves = Callable[
    [Position, RuleHistory, Tuple[Move, ...], int],
    Mapping[Move, int],
]


def derive_game_seed(base_seed: int, game_id: str) -> int:
    payload = "{}:{}".format(int(base_seed), game_id).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _decision_seed(seed: int, ply: int) -> int:
    payload = "{}:{}".format(int(seed), int(ply)).encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def score_root_moves(
    searcher,
    position: Position,
    history: RuleHistory,
    moves: Sequence[Move],
    depth: int,
) -> Mapping[Move, int]:
    scores = {}
    for move in moves:
        child = Position.from_fen(position.fen())
        child_history = history.copy()
        captured = child.piece_at(move.to_square)
        child.push(move)
        child_history.record_move(child, move, captured)
        result = searcher.search(
            child,
            depth,
            rule_history=child_history,
        )
        scores[move] = -int(result.score)
    return scores


def should_trigger(
    config: RootPerturbationConfig,
    seed: int,
    position: Position,
    history: RuleHistory,
    best_move: Optional[Move],
    best_score: int,
    completed_depth: int,
) -> bool:
    if not config.enabled or best_move is None or completed_depth < 1:
        return False
    config.validate()
    ply = len(history) + 1
    return config.start_ply <= ply <= config.end_ply


def choose_root_candidate(
    config: RootPerturbationConfig,
    seed: int,
    position: Position,
    history: RuleHistory,
    best_move: Optional[Move],
    best_score: int,
    completed_depth: int,
    score_moves: ScoreMoves,
) -> Tuple[Optional[Move], Optional[RootPerturbationEvent]]:
    if not config.enabled or best_move is None or completed_depth < 1:
        return best_move, None
    config.validate()
    ply = len(history) + 1
    if not config.start_ply <= ply <= config.end_ply:
        return best_move, None

    legal_moves = tuple(position.legal_moves())
    if len(legal_moves) <= 1:
        return best_move, None

    candidate_depth = min(ROOT_PERTURBATION_DEPTH, completed_depth)
    scores = score_moves(
        position,
        history,
        legal_moves,
        candidate_depth,
    )
    anchor_score = scores.get(best_move)
    if anchor_score is None:
        return best_move, None
    anchor_score = int(anchor_score)
    opening_scatter = (
        config.opening_scatter
        and history.root_fen == START_FEN
        and len(history) < 2
    )
    margin = (
        OPENING_SCATTER_MARGIN_CP
        if opening_scatter
        else config.score_margin_cp
    )
    limit = (
        OPENING_SCATTER_CANDIDATES
        if opening_scatter
        else config.candidate_limit
    )
    candidates = []
    for move, score in scores.items():
        gap = abs(anchor_score - int(score))
        if gap <= margin:
            candidates.append((move, int(score), int(gap)))
    candidates.sort(key=lambda item: (-item[1], item[0].coordinate()))
    if len(candidates) > limit:
        best_item = next(
            item for item in candidates if item[0] == best_move
        )
        alternatives = [
            item for item in candidates if item[0] != best_move
        ][: limit - 1]
        candidates = [best_item] + alternatives
        candidates.sort(
            key=lambda item: (-item[1], item[0].coordinate())
        )
    generator = random.Random(_decision_seed(seed, ply))
    selection_roll = generator.random()
    selected_index = min(
        len(candidates) - 1,
        int(selection_roll * len(candidates)),
    )
    selected_move, selected_score, gap = candidates[selected_index]
    event = RootPerturbationEvent(
        ply=ply,
        best_move=best_move.coordinate(),
        selected_move=selected_move.coordinate(),
        search_score=int(best_score),
        anchor_score=anchor_score,
        selected_score=int(selected_score),
        score_gap_cp=int(gap),
        roll=float(selection_roll),
        candidate_depth=int(candidate_depth),
        candidate_limit=int(limit),
        margin_cp=int(margin),
        candidate_source=(
            "hot_tt_opening_scatter"
            if opening_scatter
            else "hot_tt_depth6"
        ),
        candidates=tuple(
            (move.coordinate(), score, item_gap)
            for move, score, item_gap in candidates
        ),
    )
    return selected_move, event
