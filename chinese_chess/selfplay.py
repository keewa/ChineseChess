from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

from .evaluation import BASELINE_EVALUATOR, PIECE_VALUES
from .heldout_gate import validate_heldout_approval
from .layout import (
    BLACK,
    CANNON,
    HORSE,
    PIECES_PER_SIDE,
    RED,
    ROOK,
    square,
)
from .label_audit import audit_label_consistency
from .nnue import FEATURE_VERSION, NNUEEvaluator, load_model
from .openings import Opening, load_openings, opening_position
from .position import Move, Position, START_FEN
from .rules import (
    GAME_REPETITION_LIMIT,
    NO_LEGAL_MOVES,
    RULESET_SIMPLIFIED,
    RuleDecision,
    RuleHistory,
    judge_simplified_rules,
)
from .search import search
from .training_data import (
    FORMAT_VERSION,
    OUTCOME_DRAW,
    OUTCOME_LOSS,
    OUTCOME_WIN,
    REPRESENTATIVE_SPLIT_POLICY_VERSION,
    SPLIT_POLICY_VERSION,
    SUPPORTED_SPLIT_POLICY_VERSIONS,
    TrainingSample,
    TrainingDataReader,
    deduplicate_samples,
    position_key,
    write_dataset_manifest,
    write_training_data,
)


class GameSetup(NamedTuple):
    game_id: str
    opening: str
    opening_source: str
    opening_reference: str
    opening_family: str
    variant: str
    opening_moves: Tuple[str, ...]


class EngineConfig(NamedTuple):
    identifier: str
    command: Optional[Tuple[str, ...]] = None
    nnue_model: Optional[str] = None


class MoveRecord(NamedTuple):
    side: int
    coordinate: str
    depth: int
    score: int
    nodes: int
    time_ms: int
    engine: str

    def as_dict(self) -> dict:
        return {
            "side": _side_name(self.side),
            "move": self.coordinate,
            "depth": self.depth,
            "score": self.score,
            "nodes": self.nodes,
            "time_ms": self.time_ms,
            "engine": self.engine,
        }


class _ScheduledGame(NamedTuple):
    setup: GameSetup
    position: Position
    red_config: EngineConfig
    black_config: EngineConfig


DEFAULT_SETUP = GameSetup(
    "default",
    "startpos",
    "manual",
    "",
    "",
    "standard",
    (),
)
DEFAULT_ENGINE = EngineConfig("builtin")
DEFAULT_MAX_PLIES = 300
UNRESOLVED = "unresolved"
SYNTHETIC_SOURCE = "synthetic_filtered"
# Search and evaluation scores use centipawns: 100 is one pawn.
SYNTHETIC_MATERIAL_LIMIT_CP = 400
SYNTHETIC_SCORE_LIMIT_CP = 100
SYNTHETIC_SEARCH_DEPTH = 2
BUILTIN_OPENINGS = (
    Opening("central_cannon_exchange", ("h2e2", "h7e7")),
    Opening("right_cannon_exchange", ("b2e2", "b7e7")),
    Opening("horse_development", ("b0c2", "b9c7")),
    Opening("central_pawn", ("c3c4", "c6c5")),
)
TRAINING_SEARCH_PROFILE = "baseline_search_v1"


class GameRecord:
    __slots__ = (
        "moves",
        "winner",
        "reason",
        "ruleset",
        "touched_simplified_rule",
        "formal_data_eligible",
        "game_id",
        "opening",
        "opening_source",
        "opening_reference",
        "opening_family",
        "variant",
        "start_fen",
        "opening_moves",
        "responsible_side",
        "red_engine",
        "black_engine",
        "move_records",
    )

    def __init__(
        self,
        moves: Sequence[str],
        winner: Optional[int],
        reason: str,
        ruleset: str,
        formal_data_eligible: bool,
        touched_simplified_rule: bool = False,
        game_id: str = "manual",
        opening: str = "manual",
        opening_source: str = "manual",
        opening_reference: str = "",
        opening_family: str = "",
        variant: str = "standard",
        start_fen: str = "",
        opening_moves: Sequence[str] = (),
        responsible_side: Optional[int] = None,
        red_engine: str = DEFAULT_ENGINE.identifier,
        black_engine: str = DEFAULT_ENGINE.identifier,
        move_records: Sequence[MoveRecord] = (),
    ) -> None:
        self.moves = tuple(moves)
        self.winner = winner
        self.reason = reason
        self.ruleset = ruleset
        self.touched_simplified_rule = touched_simplified_rule
        self.formal_data_eligible = formal_data_eligible
        self.game_id = game_id
        self.opening = opening
        self.opening_source = opening_source
        self.opening_reference = opening_reference
        self.opening_family = opening_family
        self.variant = variant
        self.start_fen = start_fen
        self.opening_moves = tuple(opening_moves)
        self.responsible_side = responsible_side
        self.red_engine = red_engine
        self.black_engine = black_engine
        self.move_records = tuple(move_records)

    def as_dict(self) -> dict:
        return {
            "game_id": self.game_id,
            "opening": self.opening,
            "opening_source": self.opening_source,
            "opening_reference": self.opening_reference,
            "opening_family": self.opening_family,
            "variant": self.variant,
            "start_fen": self.start_fen,
            "opening_moves": list(self.opening_moves),
            "moves": list(self.moves),
            "move_records": [
                record.as_dict() for record in self.move_records
            ],
            "plies": len(self.moves),
            "winner": _side_name(self.winner),
            "responsible_side": _side_name(self.responsible_side),
            "termination_reason": self.reason,
            "ruleset": self.ruleset,
            "touched_simplified_rule": self.touched_simplified_rule,
            "formal_data_eligible": self.formal_data_eligible,
            "engines": {
                "red": self.red_engine,
                "black": self.black_engine,
            },
        }


def _side_name(side: Optional[int]) -> Optional[str]:
    if side is None:
        return None
    return "red" if side == RED else "black"


def _copy_position(position: Position) -> Position:
    return Position.from_fen(position.fen())


def _material_score(position: Position, color: int) -> int:
    base = color * PIECES_PER_SIDE
    return sum(
        position.pieces[base + piece_type].bit_count()
        * PIECE_VALUES[piece_type]
        for piece_type in range(PIECES_PER_SIDE)
    )


def _developed_major_count(position: Position, color: int) -> int:
    base = color * PIECES_PER_SIDE
    home_row = 0 if color == RED else 9
    home_files = (
        (ROOK, home_row, (0, 8)),
        (HORSE, home_row, (1, 7)),
        (CANNON, 2 if color == RED else 7, (1, 7)),
    )
    count = 0
    for piece_type, row, files in home_files:
        home_mask = 0
        for file_index in files:
            home_mask |= 1 << square(file_index, row)
        count += (
            position.pieces[base + piece_type] & ~home_mask
        ).bit_count()
    return count


def generate_synthetic_openings(
    count: int,
    seed: int = 20261215,
) -> Tuple[Opening, ...]:
    if count < 1:
        raise ValueError("synthetic opening count must be at least 1")

    generator = random.Random(seed)
    openings = []
    seen_positions = set()
    attempts = 0
    max_attempts = count * 200
    while len(openings) < count and attempts < max_attempts:
        attempts += 1
        target_plies = 8 + (attempts - 1) % 4
        position = Position.from_fen(START_FEN)
        history = RuleHistory(position)
        for _ in range(target_plies):
            legal_moves = position.legal_moves()
            if not legal_moves:
                break
            move = legal_moves[generator.randrange(len(legal_moves))]
            captured = position.piece_at(move.to_square)
            position.push(move)
            history.record_move(position, move, captured)
        if len(history) != target_plies:
            continue
        if history.occurrence_count() > 1:
            continue
        if position.is_in_check(position.side):
            continue
        imbalance = abs(
            _material_score(position, RED)
            - _material_score(position, RED ^ 1)
        )
        if imbalance > SYNTHETIC_MATERIAL_LIMIT_CP:
            continue
        if abs(
            _developed_major_count(position, RED)
            - _developed_major_count(position, RED ^ 1)
        ) > 1:
            continue
        score = search(
            position,
            SYNTHETIC_SEARCH_DEPTH,
        ).score
        if abs(score) > SYNTHETIC_SCORE_LIMIT_CP:
            continue
        fen = position.fen()
        if fen in seen_positions:
            continue
        openings.append(
            Opening(
                "synthetic_{:04d}".format(len(openings) + 1),
                history.entries_to_coordinates(),
                START_FEN,
                SYNTHETIC_SOURCE,
                "seed={}; target_plies={}".format(
                    seed,
                    target_plies,
                ),
                SYNTHETIC_SOURCE,
            )
        )
        seen_positions.add(fen)

    if len(openings) != count:
        raise ValueError(
            "generated only {} of {} synthetic openings".format(
                len(openings),
                count,
            )
        )
    return tuple(openings)


def select_openings(
    openings_file: Optional[Path],
    synthetic_count: Optional[int],
    synthetic_seed: int,
) -> Tuple[Opening, ...]:
    if openings_file is None and synthetic_count is None:
        return BUILTIN_OPENINGS
    real = []
    synthetic = []
    if openings_file is not None:
        real.extend(load_openings(openings_file))
    if synthetic_count is not None:
        synthetic.extend(
            generate_synthetic_openings(
                synthetic_count,
                synthetic_seed,
            )
        )
    selected = []
    for index in range(max(len(real), len(synthetic))):
        if index < len(real):
            selected.append(real[index])
        if index < len(synthetic):
            selected.append(synthetic[index])
    return tuple(selected)


def build_game_schedule(
    games: int,
    openings: Sequence[Opening] = BUILTIN_OPENINGS,
    red_config: EngineConfig = DEFAULT_ENGINE,
    black_config: EngineConfig = DEFAULT_ENGINE,
    paired: bool = True,
) -> Tuple[_ScheduledGame, ...]:
    if games < 1:
        raise ValueError("games must be at least 1")
    if not openings:
        raise ValueError("at least one opening is required")

    schedule: List[_ScheduledGame] = []
    round_number = 1
    while len(schedule) < games:
        for opening in openings:
            current_position = opening_position(opening)
            variants = [
                ("standard", current_position, red_config, black_config)
            ]
            if paired:
                variants.append(
                    (
                        "swapped",
                        current_position,
                        black_config,
                        red_config,
                    )
                )
            for variant, scheduled_position, game_red, game_black in variants:
                setup = GameSetup(
                    "r{}-{}-{}".format(
                        round_number,
                        opening.name,
                        variant,
                    ),
                    opening.name,
                    opening.source,
                    opening.reference,
                    opening.family,
                    variant,
                    opening.moves,
                )
                schedule.append(
                    _ScheduledGame(
                        setup,
                        _copy_position(scheduled_position),
                        game_red,
                        game_black,
                    )
                )
                if len(schedule) == games:
                    return tuple(schedule)
        round_number += 1
    return tuple(schedule)


class MoveDecision(NamedTuple):
    move: Optional[Move]
    record: Optional[MoveRecord]


class Player:
    def __init__(self, config: EngineConfig) -> None:
        self.config = config

    def choose(
        self,
        position: Position,
        history: RuleHistory,
        depth: int,
        node_limit: Optional[int] = None,
    ) -> MoveDecision:
        raise NotImplementedError

    def close(self) -> None:
        pass


class _SearchPlayer(Player):
    def __init__(self, config: EngineConfig) -> None:
        super().__init__(config)
        self.evaluator: Optional[NNUEEvaluator] = None
        if config.nnue_model is not None:
            self.evaluator = NNUEEvaluator(
                load_model(Path(config.nnue_model))
            )

    def choose(
        self,
        position: Position,
        history: RuleHistory,
        depth: int,
        node_limit: Optional[int] = None,
    ) -> MoveDecision:
        started = time.perf_counter()
        if self.evaluator is None:
            result = search(
                position,
                depth,
                rule_history=history,
                node_limit=node_limit,
            )
        else:
            result = search(
                position,
                depth,
                rule_history=history,
                node_limit=node_limit,
                evaluator=self.evaluator,
            )
        if result.best_move is None:
            return MoveDecision(None, None)
        record = MoveRecord(
            position.side,
            result.best_move.coordinate(),
            result.depth,
            result.score,
            result.nodes,
            int(round((time.perf_counter() - started) * 1000)),
            self.config.identifier,
        )
        return MoveDecision(result.best_move, record)


class _UcciPlayer(Player):
    def __init__(self, config: EngineConfig) -> None:
        super().__init__(config)
        if config.command is None:
            raise ValueError("UCCI player requires a command")
        self.process: Optional[subprocess.Popen[str]] = None

    def _send(self, command: str) -> None:
        if self.process is None or self.process.stdin is None:
            raise RuntimeError("engine process is not running")
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def _readline(self) -> str:
        if self.process is None or self.process.stdout is None:
            raise RuntimeError("engine process is not running")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("engine process exited unexpectedly")
        return line.rstrip("\r\n")

    def _start(self) -> None:
        if self.process is not None:
            return
        creation_flags = 0
        if os.name == "nt":
            creation_flags = subprocess.CREATE_NO_WINDOW
        self.process = subprocess.Popen(
            list(self.config.command),
            cwd=str(Path(__file__).resolve().parent.parent),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            creationflags=creation_flags,
        )
        self._send("ucci")
        while self._readline() != "ucciok":
            pass
        self._send("isready")
        while self._readline() != "readyok":
            pass

    @staticmethod
    def _parse_info(line: str) -> dict:
        result = {}
        parts = line.split()
        for index, token in enumerate(parts):
            if token in ("depth", "score", "nodes", "time"):
                if index + 1 < len(parts):
                    try:
                        result[token] = int(parts[index + 1])
                    except ValueError:
                        pass
        return result

    def choose(
        self,
        position: Position,
        history: RuleHistory,
        depth: int,
        node_limit: Optional[int] = None,
    ) -> MoveDecision:
        self._start()
        self._send("ucinewgame")
        command = "position fen {}".format(history.root_fen)
        moves = history.entries_to_coordinates()
        if moves:
            command += " moves " + " ".join(moves)
        self._send(command)
        command = "go depth {}".format(depth)
        if node_limit is not None:
            command += " nodes {}".format(node_limit)
        self._send(command)

        last_info = {}
        while True:
            line = self._readline()
            if line.startswith("info depth "):
                last_info = self._parse_info(line)
                continue
            if line == "nobestmove":
                return MoveDecision(None, None)
            if line.startswith("bestmove "):
                coordinate = line.split()[1]
                move = next(
                    (
                        candidate
                        for candidate in position.legal_moves()
                        if candidate.coordinate() == coordinate
                    ),
                    None,
                )
                if move is None:
                    raise RuntimeError(
                        "{} returned illegal move {}".format(
                            self.config.identifier,
                            coordinate,
                        )
                    )
                record = MoveRecord(
                    position.side,
                    coordinate,
                    last_info.get("depth", depth),
                    last_info.get("score", 0),
                    last_info.get("nodes", 0),
                    last_info.get("time", 0),
                    self.config.identifier,
                )
                return MoveDecision(move, record)

    def close(self) -> None:
        if self.process is None:
            return
        if self.process.poll() is None:
            try:
                self._send("quit")
                self.process.wait(timeout=2)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=2)
        for stream in (
            self.process.stdin,
            self.process.stdout,
            self.process.stderr,
        ):
            if stream is not None and not stream.closed:
                stream.close()
        self.process = None


def create_player(config: EngineConfig) -> Player:
    if config.command is None:
        return _SearchPlayer(config)
    return _UcciPlayer(config)


def _apply_move(
    position: Position,
    history: RuleHistory,
    move: Move,
) -> None:
    captured = position.piece_at(move.to_square)
    position.push(move)
    history.record_move(position, move, captured)


def _record_decision(
    position: Position,
    history: RuleHistory,
    decision: RuleDecision,
    setup: GameSetup = DEFAULT_SETUP,
    touched_simplified_rule: Optional[bool] = None,
    red_engine: str = DEFAULT_ENGINE.identifier,
    black_engine: str = DEFAULT_ENGINE.identifier,
    move_records: Sequence[MoveRecord] = (),
) -> GameRecord:
    reason = decision.reason
    if reason == NO_LEGAL_MOVES:
        winner = decision.loser ^ 1
    else:
        winner = None if decision.loser is None else decision.loser ^ 1
    if touched_simplified_rule is None:
        touched_simplified_rule = reason != NO_LEGAL_MOVES
    formal = reason == NO_LEGAL_MOVES and not touched_simplified_rule
    return GameRecord(
        history.entries_to_coordinates(),
        winner,
        reason,
        RULESET_SIMPLIFIED,
        formal,
        touched_simplified_rule=touched_simplified_rule,
        game_id=setup.game_id,
        opening=setup.opening,
        opening_source=setup.opening_source,
        opening_reference=setup.opening_reference,
        opening_family=setup.opening_family,
        variant=setup.variant,
        start_fen=history.root_fen,
        opening_moves=setup.opening_moves,
        responsible_side=decision.loser,
        red_engine=red_engine,
        black_engine=black_engine,
        move_records=move_records,
    )


def play_game(
    depth: int,
    max_plies: int = DEFAULT_MAX_PLIES,
    start_position: Optional[Position] = None,
    setup: GameSetup = DEFAULT_SETUP,
    red_player: Optional[Player] = None,
    black_player: Optional[Player] = None,
    node_limit: Optional[int] = None,
    red_depth: Optional[int] = None,
    black_depth: Optional[int] = None,
) -> GameRecord:
    if depth < 1:
        raise ValueError("depth must be at least 1")
    if max_plies < 1:
        raise ValueError("max plies must be at least 1")
    if node_limit is not None and node_limit < 1:
        raise ValueError("node limit must be at least 1")
    if red_depth is not None and red_depth < 1:
        raise ValueError("red depth must be at least 1")
    if black_depth is not None and black_depth < 1:
        raise ValueError("black depth must be at least 1")

    created_red = red_player is None
    created_black = black_player is None
    if red_player is None:
        red_player = create_player(DEFAULT_ENGINE)
    if black_player is None:
        black_player = create_player(DEFAULT_ENGINE)
    position = (
        Position.from_fen(START_FEN)
        if start_position is None
        else _copy_position(start_position)
    )
    history = RuleHistory(position)
    move_records: List[MoveRecord] = []
    try:
        while len(history) < max_plies:
            legal_moves = position.legal_moves()
            if not legal_moves:
                return _record_decision(
                    position,
                    history,
                    RuleDecision(NO_LEGAL_MOVES, position.side),
                    setup,
                    red_engine=red_player.config.identifier,
                    black_engine=black_player.config.identifier,
                    move_records=move_records,
                )
            player = red_player if position.side == RED else black_player
            move_depth = (
                red_depth
                if position.side == RED and red_depth is not None
                else black_depth
                if position.side == BLACK and black_depth is not None
                else depth
            )
            decision = player.choose(
                position,
                history,
                move_depth,
                node_limit,
            )
            if decision.move is None or decision.record is None:
                return _record_decision(
                    position,
                    history,
                    RuleDecision(NO_LEGAL_MOVES, position.side),
                    setup,
                    red_engine=red_player.config.identifier,
                    black_engine=black_player.config.identifier,
                    move_records=move_records,
                )
            if decision.move not in legal_moves:
                raise RuntimeError(
                    "{} returned an illegal self-play move".format(
                        player.config.identifier
                    )
                )
            move_records.append(decision.record)
            _apply_move(position, history, decision.move)
            rule_decision = judge_simplified_rules(
                position,
                history,
                GAME_REPETITION_LIMIT,
            )
            if rule_decision is not None:
                return _record_decision(
                    position,
                    history,
                    rule_decision,
                    setup,
                    red_engine=red_player.config.identifier,
                    black_engine=black_player.config.identifier,
                    move_records=move_records,
                )

        return GameRecord(
            history.entries_to_coordinates(),
            None,
            UNRESOLVED,
            RULESET_SIMPLIFIED,
            False,
            touched_simplified_rule=False,
            game_id=setup.game_id,
            opening=setup.opening,
            opening_source=setup.opening_source,
            opening_reference=setup.opening_reference,
            opening_family=setup.opening_family,
            variant=setup.variant,
            start_fen=history.root_fen,
            opening_moves=setup.opening_moves,
            red_engine=red_player.config.identifier,
            black_engine=black_player.config.identifier,
            move_records=move_records,
        )
    finally:
        if created_red and red_player is not None:
            red_player.close()
        if (
            created_black
            and black_player is not None
            and black_player is not red_player
        ):
            black_player.close()


def play_games(
    games: int,
    depth: int,
    max_plies: int = DEFAULT_MAX_PLIES,
    red_config: EngineConfig = DEFAULT_ENGINE,
    black_config: EngineConfig = DEFAULT_ENGINE,
    openings: Sequence[Opening] = BUILTIN_OPENINGS,
    node_limit: Optional[int] = None,
    paired: bool = True,
) -> Tuple[GameRecord, ...]:
    configs = {red_config, black_config}
    players = {config: create_player(config) for config in configs}
    try:
        return tuple(
            play_game(
                depth,
                max_plies,
                scheduled.position,
                scheduled.setup,
                players[scheduled.red_config],
                players[scheduled.black_config],
                node_limit,
            )
            for scheduled in build_game_schedule(
                games,
                openings,
                red_config=red_config,
                black_config=black_config,
                paired=paired,
            )
        )
    finally:
        for player in players.values():
            player.close()


class _WorkerSettings(NamedTuple):
    depth: int
    max_plies: int
    node_limit: Optional[int]
    red_config: EngineConfig
    black_config: EngineConfig
    training_directory: Optional[str]


_WORKER_SETTINGS: Optional[_WorkerSettings] = None
_WORKER_PLAYERS: Dict[EngineConfig, Player] = {}


def _initialize_worker(settings: _WorkerSettings) -> None:
    global _WORKER_SETTINGS
    _WORKER_SETTINGS = settings
    _WORKER_PLAYERS.clear()
    for config in {settings.red_config, settings.black_config}:
        if config.command is not None:
            raise ValueError(
                "parallel self-play requires built-in engines"
            )
        _WORKER_PLAYERS[config] = create_player(config)


class _ChunkResult(NamedTuple):
    chunk_index: int
    records: Tuple[GameRecord, ...]
    training_path: Optional[str]


def _play_worker_chunk(
    task: Tuple[int, Tuple[_ScheduledGame, ...]],
) -> _ChunkResult:
    settings = _WORKER_SETTINGS
    if settings is None:
        raise RuntimeError("self-play worker was not initialized")
    chunk_index, scheduled_games = task
    records = []
    for scheduled in scheduled_games:
        record = play_game(
            settings.depth,
            settings.max_plies,
            scheduled.position,
            scheduled.setup,
            _WORKER_PLAYERS[scheduled.red_config],
            _WORKER_PLAYERS[scheduled.black_config],
            settings.node_limit,
        )
        records.append(record)

    training_path = None
    if settings.training_directory is not None:
        path = (
            Path(settings.training_directory)
            / "shard-{:06d}.bin".format(chunk_index)
        )
        sample_count = training_sample_count(records)
        metadata = training_metadata(
            settings.depth,
            settings.max_plies,
            settings.node_limit,
            settings.red_config.identifier,
            settings.black_config.identifier,
            records,
            sample_count,
        )
        write_training_data(
            path,
            deduplicate_samples(training_samples(records)),
            metadata,
        )
        training_path = str(path)
    return _ChunkResult(chunk_index, tuple(records), training_path)


def _merge_training_shards(
    paths: Sequence[Path],
    destination: Path,
    metadata: dict,
) -> int:
    def merged_samples() -> Iterator[TrainingSample]:
        for path in paths:
            yield from TrainingDataReader(path)

    return write_training_data(
        destination,
        deduplicate_samples(merged_samples()),
        metadata,
    )


def play_games_parallel(
    games: int,
    depth: int,
    max_plies: int = DEFAULT_MAX_PLIES,
    red_config: EngineConfig = DEFAULT_ENGINE,
    black_config: EngineConfig = DEFAULT_ENGINE,
    openings: Sequence[Opening] = BUILTIN_OPENINGS,
    node_limit: Optional[int] = None,
    workers: int = 1,
    training_output: Optional[Path] = None,
    paired_schedule: bool = True,
    opening_splits: Optional[dict] = None,
    split_policy: Optional[dict] = None,
    required_coverage_families: Optional[Sequence[str]] = None,
    min_valid_games_per_family: int = 0,
    min_unique_positions_per_family: int = 0,
) -> Tuple[GameRecord, ...]:
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if (
        min_valid_games_per_family > 0
        or min_unique_positions_per_family > 0
    ) and not required_coverage_families:
        raise ValueError("coverage requirements need required families")
    if (
        red_config.command is not None
        or black_config.command is not None
    ):
        raise ValueError(
            "parallel self-play requires built-in engines"
        )
    if workers == 1:
        records = play_games(
            games,
            depth,
            max_plies,
            red_config,
            black_config,
            openings,
            node_limit,
            paired_schedule,
        )
        coverage = (
            training_coverage(records)
            if training_output is not None
            or min_valid_games_per_family > 0
            or min_unique_positions_per_family > 0
            else None
        )
        if coverage is not None:
            validate_training_coverage(
                coverage,
                required_coverage_families or (),
                min_valid_games_per_family,
                min_unique_positions_per_family,
            )
        if training_output is not None:
            sample_count = training_sample_count(records)
            label_audit = audit_label_consistency(
                training_samples(records)
            )
            metadata = training_metadata(
                depth,
                max_plies,
                node_limit,
                red_config.identifier,
                black_config.identifier,
                records,
                sample_count,
                opening_splits,
                split_policy,
                coverage,
            )
            write_training_data(
                training_output,
                deduplicate_samples(training_samples(records)),
                metadata,
            )
            write_dataset_manifest(
                training_output,
                sample_count,
                label_audit,
            )
        return records

    schedule = build_game_schedule(
        games,
        openings,
        red_config=red_config,
        black_config=black_config,
        paired=paired_schedule,
    )
    target_chunks = min(len(schedule), workers * 4)
    chunk_size = (
        len(schedule) + target_chunks - 1
    ) // target_chunks
    tasks = [
        (index, schedule[start : start + chunk_size])
        for index, start in enumerate(
            range(0, len(schedule), chunk_size)
        )
    ]
    training_context = None
    training_directory = None
    if training_output is not None:
        training_output = Path(training_output)
        training_output.parent.mkdir(parents=True, exist_ok=True)
        training_context = tempfile.TemporaryDirectory(
            dir=training_output.parent,
            prefix=".{}.".format(training_output.name),
        )
        training_directory = training_context.name
    settings = _WorkerSettings(
        depth,
        max_plies,
        node_limit,
        red_config,
        black_config,
        training_directory,
    )
    try:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_worker,
            initargs=(settings,),
        ) as executor:
            results = list(executor.map(_play_worker_chunk, tasks))
        results.sort(key=lambda result: result.chunk_index)
        records = tuple(
            record
            for result in results
            for record in result.records
        )
        coverage = (
            training_coverage(records)
            if training_output is not None
            or min_valid_games_per_family > 0
            or min_unique_positions_per_family > 0
            else None
        )
        if coverage is not None:
            validate_training_coverage(
                coverage,
                required_coverage_families or (),
                min_valid_games_per_family,
                min_unique_positions_per_family,
            )
        if training_output is not None:
            shard_paths = [
                Path(result.training_path)
                for result in results
                if result.training_path is not None
            ]
            sample_count = training_sample_count(records)
            label_audit = audit_label_consistency(
                training_samples(records)
            )
            metadata = training_metadata(
                depth,
                max_plies,
                node_limit,
                red_config.identifier,
                black_config.identifier,
                records,
                sample_count,
                opening_splits,
                split_policy,
                coverage,
            )
            _merge_training_shards(
                shard_paths,
                training_output,
                metadata,
            )
            write_dataset_manifest(
                training_output,
                sample_count,
                label_audit,
            )
        return records
    finally:
        if training_context is not None:
            training_context.cleanup()


def summarize(records: Sequence[GameRecord]) -> dict:
    reasons = Counter(record.reason for record in records)
    opening_sources = Counter(
        record.opening_source for record in records
    )
    opening_families = Counter(
        record.opening_family or "unclassified"
        for record in records
    )
    results = Counter(
        "unresolved"
        if record.reason == UNRESOLVED
        else "draw"
        if record.winner is None
        else _side_name(record.winner)
        for record in records
    )
    return {
        "games": len(records),
        "unique_start_positions": len(
            {record.start_fen for record in records}
        ),
        "opening_sources": dict(sorted(opening_sources.items())),
        "opening_families": dict(sorted(opening_families.items())),
        "touched_simplified_rule": sum(
            record.touched_simplified_rule for record in records
        ),
        "formal_data_eligible": sum(
            record.formal_data_eligible for record in records
        ),
        "excluded_from_formal_data": sum(
            not record.formal_data_eligible for record in records
        ),
        "reasons": dict(sorted(reasons.items())),
        "results": dict(sorted(results.items())),
    }


def summarize_report_data(report: dict) -> dict:
    games = report.get("games")
    if not isinstance(games, list):
        raise ValueError("report must contain a games list")

    red_wins = 0
    black_wins = 0
    draws = 0
    unresolved = 0
    reasons = Counter()
    for game in games:
        if not isinstance(game, dict):
            raise ValueError("each report game must be an object")
        reason = game.get("termination_reason")
        if not isinstance(reason, str):
            raise ValueError("each report game requires a termination_reason")
        reasons[reason] += 1
        winner = game.get("winner")
        if reason == UNRESOLVED:
            unresolved += 1
        elif winner == "red":
            red_wins += 1
        elif winner == "black":
            black_wins += 1
        elif winner is None:
            draws += 1
        else:
            raise ValueError("invalid winner in report: {!r}".format(winner))

    total = len(games)
    denominator = total or 1
    return {
        "games": total,
        "red_wins": red_wins,
        "black_wins": black_wins,
        "draws": draws,
        "unresolved": unresolved,
        "red_win_rate": red_wins / denominator,
        "black_win_rate": black_wins / denominator,
        "draw_rate": draws / denominator,
        "unresolved_rate": unresolved / denominator,
        "decisive_rate": (red_wins + black_wins) / denominator,
        "formal_data_eligible": sum(
            bool(game.get("formal_data_eligible")) for game in games
        ),
        "excluded_from_formal_data": sum(
            not bool(game.get("formal_data_eligible")) for game in games
        ),
        "reasons": dict(sorted(reasons.items())),
    }


def summarize_report_file(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("report root must be an object")
    return summarize_report_data(data)


def build_report(
    records: Sequence[GameRecord],
    depth: int,
    max_plies: int,
    node_limit: Optional[int] = None,
    mode: str = "comparison",
    opening_splits: Optional[dict] = None,
    split_policy: Optional[dict] = None,
    heldout_approval: Optional[dict] = None,
) -> dict:
    settings = {
        "mode": mode,
        "depth": depth,
        "max_plies": max_plies,
        "nodes_per_move": node_limit,
    }
    if opening_splits is not None:
        settings["opening_splits"] = dict(sorted(opening_splits.items()))
    if split_policy is not None:
        settings["split_policy"] = split_policy
    if heldout_approval is not None:
        settings["heldout_approval"] = heldout_approval
    return {
        "settings": settings,
        "summary": summarize(records),
        "games": [record.as_dict() for record in records],
    }


def write_report(
    path: Path,
    records: Sequence[GameRecord],
    depth: int,
    max_plies: int,
    node_limit: Optional[int] = None,
    mode: str = "comparison",
    opening_splits: Optional[dict] = None,
    split_policy: Optional[dict] = None,
    heldout_approval: Optional[dict] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(
            build_report(
                records,
                depth,
                max_plies,
                node_limit,
                mode,
                opening_splits,
                split_policy,
                heldout_approval,
            ),
            stream,
            ensure_ascii=False,
            indent=2,
        )
        stream.write("\n")


def formal_records(records: Sequence[GameRecord]) -> Tuple[GameRecord, ...]:
    return tuple(
        record for record in records if record.formal_data_eligible
    )


def training_samples(
    records: Sequence[GameRecord],
) -> Iterator[TrainingSample]:
    for record in records:
        if not _training_eligible(record):
            continue
        yield from _game_samples(record)


def all_training_samples(record: GameRecord) -> Iterator[TrainingSample]:
    """Yield every played position regardless of how the game terminated."""
    yield from _game_samples(record)


def _game_samples(record: GameRecord) -> Iterator[TrainingSample]:
    if len(record.moves) != len(record.move_records):
        raise ValueError("game record is missing move search scores")
    position = Position.from_fen(record.start_fen)
    for sequence_index, (coordinate, move_record) in enumerate(
        zip(record.moves, record.move_records)
    ):
        if move_record.side != position.side:
            raise ValueError("move record side does not match position")
        move = next(
            (
                candidate
                for candidate in position.legal_moves()
                if candidate.coordinate() == coordinate
            ),
            None,
        )
        if move is None:
            raise ValueError(
                "game record contains illegal move {}".format(coordinate)
            )
        if record.winner is None:
            outcome = OUTCOME_DRAW
        elif position.side == record.winner:
            outcome = OUTCOME_WIN
        else:
            outcome = OUTCOME_LOSS
        yield TrainingSample(
            Position(
                list(position.pieces),
                position.side,
                position.halfmove_clock,
                position.fullmove_number,
            ),
            outcome,
            move_record.score,
            move_record.depth,
            move_record.nodes,
            sequence_index,
            move.from_square,
            move.to_square,
            record.opening,
            record.game_id,
        )
        position.push(move)


def _training_eligible(record: GameRecord) -> bool:
    return (
        record.formal_data_eligible
        and not record.touched_simplified_rule
        and record.winner is not None
    )


def training_sample_count(records: Sequence[GameRecord]) -> int:
    return sum(
        len(record.moves)
        for record in records
        if _training_eligible(record)
    )


def training_coverage(records: Sequence[GameRecord]) -> dict:
    valid_games = Counter()
    family_by_opening = {}
    for record in records:
        family_by_opening[record.opening] = (
            record.opening_family or "unclassified"
        )
        if _training_eligible(record):
            valid_games[family_by_opening[record.opening]] += 1
    positions = Counter()
    seen = set()
    for sample in training_samples(records):
        key = position_key(sample)
        if key in seen:
            continue
        seen.add(key)
        positions[family_by_opening[sample.opening_id]] += 1
    families = sorted(set(valid_games) | set(positions))
    return {
        "valid_games_by_family": {
            family: valid_games[family] for family in families
        },
        "unique_positions_by_family": {
            family: positions[family] for family in families
        },
        "total_valid_games": sum(valid_games.values()),
        "total_unique_positions": sum(positions.values()),
    }


def validate_training_coverage(
    coverage: dict,
    required_families: Sequence[str],
    min_valid_games: int,
    min_unique_positions: int,
) -> None:
    deficiencies = []
    valid = coverage["valid_games_by_family"]
    positions = coverage["unique_positions_by_family"]
    for family in sorted(set(required_families)):
        games = valid.get(family, 0)
        unique = positions.get(family, 0)
        if games < min_valid_games or unique < min_unique_positions:
            deficiencies.append(
                "{}: valid_games={} (need {}), "
                "unique_positions={} (need {})".format(
                    family,
                    games,
                    min_valid_games,
                    unique,
                    min_unique_positions,
                )
            )
    if deficiencies:
        raise ValueError(
            "training coverage requirements not met: "
            + "; ".join(deficiencies)
        )


def training_metadata(
    depth: int,
    max_plies: int,
    node_limit: Optional[int],
    red_engine: str,
    black_engine: str,
    records: Sequence[GameRecord],
    sample_count: int,
    opening_splits: Optional[dict] = None,
    split_policy: Optional[dict] = None,
    coverage: Optional[dict] = None,
) -> dict:
    eligible_games = sum(
        _training_eligible(record)
        for record in records
    )
    metadata = {
        "search_profile": TRAINING_SEARCH_PROFILE,
        "evaluator": BASELINE_EVALUATOR.identifier,
        "ruleset": RULESET_SIMPLIFIED,
        "data_format_version": FORMAT_VERSION,
        "feature_version": FEATURE_VERSION,
        "dedup_key": "piece_bitboards_and_side_to_move",
        "score_unit": "centipawn",
        "score_perspective": "side_to_move",
        "outcome_perspective": "side_to_move",
        "settings": {
            "max_depth": depth,
            "max_plies": max_plies,
            "nodes_per_move": node_limit,
        },
        "engines": {
            "red": red_engine,
            "black": black_engine,
        },
        "games": len(records),
        "eligible_games": eligible_games,
        "excluded_games": len(records) - eligible_games,
        "samples": sample_count,
    }
    if opening_splits is not None:
        metadata["opening_splits"] = dict(sorted(opening_splits.items()))
    if split_policy is not None:
        metadata["split_policy"] = split_policy
    if coverage is not None:
        metadata["coverage"] = coverage
    return metadata


def _stable_opening_key(
    seed: int,
    *parts: str,
) -> str:
    return hashlib.sha256(
        "{}:{}".format(seed, ":".join(parts)).encode("utf-8")
    ).hexdigest()


def _opening_family(opening: Opening) -> str:
    return opening.family or "unclassified"


class OpeningSplitPlan(NamedTuple):
    assignments: Dict[str, str]
    metadata: dict


def plan_opening_splits(
    openings: Sequence[Opening],
    seed: int = 20261215,
    policy: str = SPLIT_POLICY_VERSION,
) -> OpeningSplitPlan:
    if not openings:
        raise ValueError("at least one opening is required")
    if policy not in SUPPORTED_SPLIT_POLICY_VERSIONS:
        raise ValueError("unsupported opening split policy")
    grouped: Dict[str, List[Opening]] = {}
    for opening in openings:
        grouped.setdefault(_opening_family(opening), []).append(opening)
    families = sorted(grouped)
    if policy == REPRESENTATIVE_SPLIT_POLICY_VERSION:
        assignments: Dict[str, str] = {}
        family_counts = {}
        for family in families:
            members = sorted(
                grouped[family],
                key=lambda opening: _stable_opening_key(
                    seed,
                    "representative-member",
                    opening.source,
                    family,
                    opening.name,
                ),
            )
            count = len(members)
            if count >= 4:
                validation_count = max(1, int(count * 0.10 + 0.5))
                development_count = max(1, int(count * 0.15 + 0.5))
                heldout_count = max(1, int(count * 0.15 + 0.5))
                while (
                    validation_count
                    + development_count
                    + heldout_count
                    >= count
                ):
                    largest = max(
                        (
                            ("validation", validation_count),
                            ("development", development_count),
                            ("heldout", heldout_count),
                        ),
                        key=lambda item: item[1],
                    )[0]
                    if largest == "validation":
                        validation_count -= 1
                    elif largest == "development":
                        development_count -= 1
                    else:
                        heldout_count -= 1
                train_count = (
                    count
                    - validation_count
                    - development_count
                    - heldout_count
                )
            elif count == 3:
                train_count, validation_count = 1, 1
                development_count, heldout_count = 1, 0
            elif count == 2:
                train_count, validation_count = 1, 1
                development_count, heldout_count = 0, 0
            else:
                train_count, validation_count = 1, 0
                development_count, heldout_count = 0, 0
            boundaries = (
                (validation_count, "validation"),
                (development_count, "development"),
                (heldout_count, "heldout"),
                (train_count, "train"),
            )
            offset = 0
            for amount, split in boundaries:
                for opening in members[offset:offset + amount]:
                    assignments[opening.name] = split
                offset += amount
            family_counts[family] = {
                "total": count,
                "train": train_count,
                "validation": validation_count,
                "development": development_count,
                "heldout": heldout_count,
                "held_out": False,
            }
        metadata = {
            "version": REPRESENTATIVE_SPLIT_POLICY_VERSION,
            "seed": seed,
            "held_out_family": None,
            "heldout_scope": "representative_openings",
            "has_holdout": any(
                counts["heldout"] > 0 for counts in family_counts.values()
            ),
            "families": family_counts,
        }
        return OpeningSplitPlan(assignments, metadata)

    held_out_family = None
    if len(families) >= 2:
        held_out_family = min(
            families,
            key=lambda family: _stable_opening_key(
                seed,
                "holdout",
                family,
            ),
        )

    assignments: Dict[str, str] = {}
    family_counts = {}
    for family in families:
        members = sorted(
            grouped[family],
            key=lambda opening: _stable_opening_key(
                seed,
                "member",
                opening.source,
                family,
                opening.name,
            ),
        )
        count = len(members)
        if family == held_out_family:
            validation_count = 0
            development_count = count
        elif count >= 3:
            validation_count = max(1, round(count * 0.15))
            development_count = max(1, round(count * 0.15))
            if validation_count + development_count >= count:
                validation_count = 1
                development_count = 1
        elif count == 2:
            validation_count = 1
            development_count = 0
        else:
            validation_count = 0
            development_count = 0
        train_count = count - validation_count - development_count
        for index, opening in enumerate(members):
            if index < validation_count:
                split = "validation"
            elif index < validation_count + development_count:
                if family == held_out_family:
                    split = "heldout"
                else:
                    split = "development"
            else:
                split = "train"
            assignments[opening.name] = split
        family_counts[family] = {
            "total": count,
            "train": train_count,
            "validation": validation_count,
            "development": development_count,
            "heldout": (
                count if family == held_out_family else 0
            ),
            "held_out": family == held_out_family,
        }
    metadata = {
        "version": SPLIT_POLICY_VERSION,
        "seed": seed,
        "held_out_family": held_out_family,
        "has_holdout": held_out_family is not None,
        "families": family_counts,
    }
    return OpeningSplitPlan(assignments, metadata)


def partition_openings(
    openings: Sequence[Opening],
    seed: int = 20261215,
) -> Dict[str, str]:
    return plan_opening_splits(openings, seed).assignments


def balanced_opening_order(
    openings: Sequence[Opening],
    seed: int = 20261215,
) -> Tuple[Opening, ...]:
    grouped: Dict[str, List[Opening]] = {}
    for opening in openings:
        grouped.setdefault(_opening_family(opening), []).append(opening)
    coverage = []
    selected = set()
    for family in sorted(grouped):
        ordered = sorted(
            grouped[family],
            key=lambda opening: _stable_opening_key(
                seed,
                "family-order",
                _opening_family(opening),
                opening.name,
            ),
        )
        coverage.append(ordered[0])
        selected.add(ordered[0].name)
    remaining = sorted(
        (
            opening
            for opening in openings
            if opening.name not in selected
        ),
        key=lambda opening: _stable_opening_key(
            seed,
            "remaining-order",
            _opening_family(opening),
            opening.name,
        ),
    )
    return tuple(coverage + remaining)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chinese chess self-play")
    parser.add_argument("--games", type=int)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--nodes-per-move", type=int)
    parser.add_argument("--max-plies", type=int, default=DEFAULT_MAX_PLIES)
    parser.add_argument(
        "--openings-file",
        type=Path,
        help="opening JSON file or directory of single-game JSON files",
    )
    parser.add_argument(
        "--synthetic-openings",
        type=int,
        help="add deterministic filtered synthetic openings",
    )
    parser.add_argument("--synthetic-seed", type=int, default=20261215)
    parser.add_argument("--red-engine", type=Path)
    parser.add_argument("--red-engine-name")
    parser.add_argument("--red-engine-arg", action="append")
    parser.add_argument("--red-nnue-model", type=Path)
    parser.add_argument("--black-engine", type=Path)
    parser.add_argument("--black-engine-name")
    parser.add_argument("--black-engine-arg", action="append")
    parser.add_argument("--black-nnue-model", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        help="write full settings and per-game evidence as JSON",
    )
    parser.add_argument(
        "--dump-training-data",
        type=Path,
        help="write eligible positions and labels to a binary training file",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel built-in self-play processes",
    )
    parser.add_argument(
        "--mode",
        choices=("comparison", "training"),
        default="comparison",
        help="paired comparison games or unpaired training-data games",
    )
    parser.add_argument(
        "--opening-split",
        choices=(
            "all",
            "train",
            "validation",
            "development",
            "heldout",
            "test",
        ),
        default="all",
        help="restrict selected openings to one fixed partition",
    )
    parser.add_argument("--split-seed", type=int, default=20261215)
    parser.add_argument(
        "--split-policy",
        choices=SUPPORTED_SPLIT_POLICY_VERSIONS,
        default=SPLIT_POLICY_VERSION,
    )
    parser.add_argument(
        "--heldout-approval",
        type=Path,
        help="frozen evidence manifest required for final heldout comparison",
    )
    parser.add_argument(
        "--require-valid-games-per-family",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--require-unique-positions-per-family",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--summarize",
        type=Path,
        help="read an existing per-game JSON report instead of playing",
    )
    return parser


def _engine_config(
    path: Optional[Path],
    name: Optional[str],
    arguments: Optional[Sequence[str]],
    nnue_model: Optional[Path],
    side: str,
) -> EngineConfig:
    if path is not None and nnue_model is not None:
        raise ValueError(
            "--{}-engine and --{}-nnue-model cannot be combined".format(
                side,
                side,
            )
        )
    if nnue_model is not None:
        if arguments:
            raise ValueError(
                "--{}-engine-arg cannot be used with an NNUE model".format(
                    side
                )
            )
        return EngineConfig(
            name or "nnue-{}".format(nnue_model.stem),
            None,
            str(nnue_model),
        )
    if path is None:
        if arguments:
            raise ValueError(
                "--{}-engine-arg requires --{}-engine".format(side, side)
            )
        return EngineConfig("builtin-{}".format(side))
    identifier = name or path.stem
    return EngineConfig(
        identifier,
        (str(path), *tuple(arguments or ())),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.summarize is not None:
        try:
            summary = summarize_report_file(args.summarize)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print("error: {}".format(exc), file=sys.stderr)
            return 2
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if args.games is not None and args.games < 1:
        print("error: games must be at least 1", file=sys.stderr)
        return 2
    if args.workers < 1:
        print("error: workers must be at least 1", file=sys.stderr)
        return 2
    if (
        args.require_valid_games_per_family < 0
        or args.require_unique_positions_per_family < 0
    ):
        print("error: coverage requirements cannot be negative", file=sys.stderr)
        return 2
    try:
        red_config = _engine_config(
            args.red_engine,
            args.red_engine_name,
            args.red_engine_arg,
            args.red_nnue_model,
            "red",
        )
        black_config = _engine_config(
            args.black_engine,
            args.black_engine_name,
            args.black_engine_arg,
            args.black_nnue_model,
            "black",
        )
        openings = select_openings(
            args.openings_file,
            args.synthetic_openings,
            args.synthetic_seed,
        )
        split_plan = plan_opening_splits(
            openings,
            args.split_seed,
            args.split_policy,
        )
        opening_splits = split_plan.assignments
        if args.opening_split != "all":
            if args.opening_split == "test":
                openings = tuple(
                    opening
                    for opening in openings
                    if opening_splits[opening.name]
                    in {"development", "test"}
                )
            else:
                openings = tuple(
                    opening
                    for opening in openings
                    if opening_splits[opening.name] == args.opening_split
                )
            if not openings:
                raise ValueError(
                    "no openings belong to the {} split".format(
                        args.opening_split
                    )
                )
        if args.mode == "training":
            openings = balanced_opening_order(
                openings,
                args.split_seed,
            )
        heldout_approval = None
        if args.opening_split == "heldout":
            if args.mode != "comparison":
                raise ValueError(
                    "heldout openings are comparison-only"
                )
            if args.heldout_approval is None:
                raise ValueError(
                    "--opening-split heldout requires --heldout-approval"
                )
            heldout_approval = validate_heldout_approval(
                args.heldout_approval,
                [
                    (
                        Path(red_config.nnue_model)
                        if red_config.nnue_model is not None
                        else None
                    ),
                    (
                        Path(black_config.nnue_model)
                        if black_config.nnue_model is not None
                        else None
                    ),
                ],
                args.depth,
                args.max_plies,
                args.nodes_per_move,
            )
        elif args.heldout_approval is not None:
            raise ValueError(
                "--heldout-approval is only valid for the heldout split"
            )
        coverage_requested = (
            args.require_valid_games_per_family > 0
            or args.require_unique_positions_per_family > 0
        )
        if coverage_requested:
            if args.mode != "training":
                raise ValueError(
                    "coverage requirements apply to training mode"
                )
            if args.dump_training_data is None:
                raise ValueError(
                    "coverage requirements need --dump-training-data"
                )
            if args.opening_split not in ("train", "validation"):
                raise ValueError(
                    "coverage checks require train or validation split"
                )
            if args.games is not None and args.games != len(openings):
                raise ValueError(
                    "coverage runs use every selected opening exactly once; "
                    "omit --games or set it to {}".format(len(openings))
                )
            games = len(openings)
            required_families = tuple(
                sorted({_opening_family(opening) for opening in openings})
            )
        else:
            games = args.games if args.games is not None else 1
            required_families = None
        if (
            args.dump_training_data is not None
            and args.mode != "training"
        ):
            raise ValueError(
                "--dump-training-data requires --mode training"
            )
        if (
            args.dump_training_data is not None
            or args.workers > 1
        ) and (
            red_config.command is not None
            or black_config.command is not None
        ):
            raise ValueError(
                "parallel self-play and training export currently require "
                "built-in engines"
            )
        if args.dump_training_data is not None and (
            red_config.nnue_model is not None
            or black_config.nnue_model is not None
        ):
            raise ValueError(
                "training data export currently requires the baseline "
                "evaluator"
            )
        selected_splits = (
            opening_splits
            if args.mode == "training"
            else None
        )
        records = play_games_parallel(
            games,
            args.depth,
            args.max_plies,
            red_config,
            black_config,
            openings,
            args.nodes_per_move,
            args.workers,
            args.dump_training_data,
            paired_schedule=args.mode == "comparison",
            opening_splits=selected_splits,
            split_policy=split_plan.metadata,
            required_coverage_families=required_families,
            min_valid_games_per_family=(
                args.require_valid_games_per_family
            ),
            min_unique_positions_per_family=(
                args.require_unique_positions_per_family
            ),
        )
        if args.output is not None:
            write_report(
                args.output,
                records,
                args.depth,
                args.max_plies,
                args.nodes_per_move,
                args.mode,
                selected_splits,
                split_plan.metadata,
                heldout_approval,
            )
        sample_count = None
        training_report = None
        if args.dump_training_data is not None:
            sample_count = TrainingDataReader(
                args.dump_training_data
            ).metadata["samples"]
            manifest_path = Path(
                str(args.dump_training_data) + ".manifest.json"
            )
            training_report = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
    except (OSError, RuntimeError, ValueError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 2
    summary = summarize(records)
    if sample_count is not None:
        summary["training_samples"] = sample_count
        summary["training_data"] = training_report
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
