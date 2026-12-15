from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence, Tuple

from .layout import (
    PIECES_PER_SIDE,
    PIECE_TYPE_COUNT,
    RED,
    SQUARE_COUNT,
    iter_bits,
)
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


class Opening(NamedTuple):
    name: str
    moves: Tuple[str, ...]
    fen: str = START_FEN


class GameSetup(NamedTuple):
    game_id: str
    opening: str
    variant: str
    opening_moves: Tuple[str, ...]


class EngineConfig(NamedTuple):
    identifier: str
    command: Optional[Tuple[str, ...]] = None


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


DEFAULT_SETUP = GameSetup("default", "startpos", "standard", ())
DEFAULT_ENGINE = EngineConfig("builtin")
UNRESOLVED = "unresolved"
BUILTIN_OPENINGS = (
    Opening("central_cannon_exchange", ("h2e2", "h7e7")),
    Opening("right_cannon_exchange", ("b2e2", "b7e7")),
    Opening("horse_development", ("b0c2", "b9c7")),
    Opening("central_pawn", ("c3c4", "c6c5")),
)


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


def _opening_position(opening: Opening) -> Position:
    position = Position.from_fen(opening.fen)
    for coordinate in opening.moves:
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
                "illegal opening move {} in {}".format(
                    coordinate,
                    opening.name,
                )
            )
        position.push(move)
    return position


def load_openings(path: Path) -> Tuple[Opening, ...]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("openings") if isinstance(data, dict) else data
    if not isinstance(items, list) or not items:
        raise ValueError("openings file must contain a non-empty list")

    openings = []
    names = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("each opening must be an object")
        name = item.get("name")
        fen = item.get("fen", START_FEN)
        moves = item.get("moves", ())
        if not isinstance(name, str) or not name:
            raise ValueError("each opening requires a non-empty name")
        if name in names:
            raise ValueError("duplicate opening name: {}".format(name))
        if not isinstance(fen, str):
            raise ValueError("opening FEN must be a string")
        if not isinstance(moves, list) or not all(
            isinstance(move, str) for move in moves
        ):
            raise ValueError("opening moves must be a list of strings")
        opening = Opening(name, tuple(moves), fen)
        _opening_position(opening)
        openings.append(opening)
        names.add(name)
    return tuple(openings)


def _mirror_position(position: Position) -> Position:
    pieces = [0] * PIECE_TYPE_COUNT
    for piece, mask in enumerate(position.pieces):
        color, piece_type = divmod(piece, PIECES_PER_SIDE)
        target_piece = (color ^ 1) * PIECES_PER_SIDE + piece_type
        for source in iter_bits(mask):
            target = SQUARE_COUNT - 1 - source
            pieces[target_piece] |= 1 << target
    return Position(
        pieces,
        position.side ^ 1,
        position.halfmove_clock,
        position.fullmove_number,
    )


def build_game_schedule(
    games: int,
    openings: Sequence[Opening] = BUILTIN_OPENINGS,
    red_config: EngineConfig = DEFAULT_ENGINE,
    black_config: EngineConfig = DEFAULT_ENGINE,
) -> Tuple[_ScheduledGame, ...]:
    if games < 1:
        raise ValueError("games must be at least 1")
    if not openings:
        raise ValueError("at least one opening is required")

    schedule: List[_ScheduledGame] = []
    round_number = 1
    while len(schedule) < games:
        for opening in openings:
            standard = _opening_position(opening)
            mirrored = _mirror_position(standard)
            for variant, position, game_red, game_black in (
                ("standard", standard, red_config, black_config),
                ("mirrored", mirrored, black_config, red_config),
            ):
                setup = GameSetup(
                    "r{}-{}-{}".format(
                        round_number,
                        opening.name,
                        variant,
                    ),
                    opening.name,
                    variant,
                    opening.moves,
                )
                schedule.append(
                    _ScheduledGame(
                        setup,
                        _copy_position(position),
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
    def choose(
        self,
        position: Position,
        history: RuleHistory,
        depth: int,
        node_limit: Optional[int] = None,
    ) -> MoveDecision:
        started = time.perf_counter()
        result = search(
            position,
            depth,
            rule_history=history,
            node_limit=node_limit,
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
    max_plies: int = 300,
    start_position: Optional[Position] = None,
    setup: GameSetup = DEFAULT_SETUP,
    red_player: Optional[Player] = None,
    black_player: Optional[Player] = None,
    node_limit: Optional[int] = None,
) -> GameRecord:
    if depth < 1:
        raise ValueError("depth must be at least 1")
    if max_plies < 1:
        raise ValueError("max plies must be at least 1")
    if node_limit is not None and node_limit < 1:
        raise ValueError("node limit must be at least 1")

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
            decision = player.choose(
                position,
                history,
                depth,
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
    max_plies: int = 300,
    red_config: EngineConfig = DEFAULT_ENGINE,
    black_config: EngineConfig = DEFAULT_ENGINE,
    openings: Sequence[Opening] = BUILTIN_OPENINGS,
    node_limit: Optional[int] = None,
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
            )
        )
    finally:
        for player in players.values():
            player.close()


def summarize(records: Sequence[GameRecord]) -> dict:
    reasons = Counter(record.reason for record in records)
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


def build_report(
    records: Sequence[GameRecord],
    depth: int,
    max_plies: int,
    node_limit: Optional[int] = None,
) -> dict:
    return {
        "settings": {
            "depth": depth,
            "max_plies": max_plies,
            "nodes_per_move": node_limit,
        },
        "summary": summarize(records),
        "games": [record.as_dict() for record in records],
    }


def write_report(
    path: Path,
    records: Sequence[GameRecord],
    depth: int,
    max_plies: int,
    node_limit: Optional[int] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(
            build_report(records, depth, max_plies, node_limit),
            stream,
            ensure_ascii=False,
            indent=2,
        )
        stream.write("\n")


def formal_records(records: Sequence[GameRecord]) -> Tuple[GameRecord, ...]:
    return tuple(
        record for record in records if record.formal_data_eligible
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chinese chess self-play")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--nodes-per-move", type=int)
    parser.add_argument("--max-plies", type=int, default=300)
    parser.add_argument(
        "--openings-file",
        type=Path,
        help="JSON list of named FEN and optional coordinate move prefixes",
    )
    parser.add_argument("--red-engine", type=Path)
    parser.add_argument("--red-engine-name")
    parser.add_argument("--red-engine-arg", action="append")
    parser.add_argument("--black-engine", type=Path)
    parser.add_argument("--black-engine-name")
    parser.add_argument("--black-engine-arg", action="append")
    parser.add_argument(
        "--output",
        type=Path,
        help="write full settings and per-game evidence as JSON",
    )
    return parser


def _engine_config(
    path: Optional[Path],
    name: Optional[str],
    arguments: Optional[Sequence[str]],
    side: str,
) -> EngineConfig:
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
    if args.games < 1:
        print("error: games must be at least 1", file=sys.stderr)
        return 2
    try:
        red_config = _engine_config(
            args.red_engine,
            args.red_engine_name,
            args.red_engine_arg,
            "red",
        )
        black_config = _engine_config(
            args.black_engine,
            args.black_engine_name,
            args.black_engine_arg,
            "black",
        )
        openings = (
            BUILTIN_OPENINGS
            if args.openings_file is None
            else load_openings(args.openings_file)
        )
        records = play_games(
            args.games,
            args.depth,
            args.max_plies,
            red_config,
            black_config,
            openings,
            args.nodes_per_move,
        )
        if args.output is not None:
            write_report(
                args.output,
                records,
                args.depth,
                args.max_plies,
                args.nodes_per_move,
            )
    except (OSError, RuntimeError, ValueError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 2
    print(json.dumps(summarize(records), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
