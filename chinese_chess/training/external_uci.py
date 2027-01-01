from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import NamedTuple, Optional

from chinese_chess.core.position import Move, Position
from chinese_chess.core.rules import RuleHistory
from chinese_chess.search.results import MATE_SCORE
from chinese_chess.training.selfplay import (
    EngineConfig,
    MoveDecision,
    MoveRecord,
    Player,
)


class ExternalEngineConfig(NamedTuple):
    path: Path
    working_directory: Optional[Path] = None
    name: Optional[str] = None
    hash_mb: int = 16
    threads: int = 1


class ExternalUciPlayer(Player):
    """Drive an external UCI xiangqi engine for both sides of a game."""

    def __init__(
        self,
        config: EngineConfig,
        working_directory: Path,
        hash_mb: int = 16,
        threads: int = 1,
    ) -> None:
        super().__init__(config)
        if config.command is None:
            raise ValueError("external engine requires a command")
        if hash_mb < 1 or threads < 1:
            raise ValueError("hash size and threads must be positive")
        self.working_directory = Path(working_directory)
        self.hash_mb = hash_mb
        self.threads = threads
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

    def _read_until(self, expected: str) -> None:
        while self._readline() != expected:
            pass

    def _start(self) -> None:
        if self.process is not None:
            return
        creation_flags = 0
        if os.name == "nt":
            creation_flags = subprocess.CREATE_NO_WINDOW
        self.process = subprocess.Popen(
            list(self.config.command or ()),
            cwd=str(self.working_directory),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creation_flags,
        )
        self._send("uci")
        self._read_until("uciok")
        self._send("setoption name Threads value {}".format(self.threads))
        self._send("setoption name Hash value {}".format(self.hash_mb))
        self._send("setoption name MultiPV value 1")
        self._send("isready")
        self._read_until("readyok")

    def reset(self) -> None:
        self._start()
        self._send("ucinewgame")
        self._send("setoption name Clear Hash")
        self._send("isready")
        self._read_until("readyok")

    @staticmethod
    def _parse_info(line: str) -> dict:
        parts = line.split()
        result = {}
        for index, token in enumerate(parts):
            if token in ("depth", "nodes", "time") and index + 1 < len(parts):
                try:
                    result[token] = int(parts[index + 1])
                except ValueError:
                    pass
            elif token == "score" and index + 2 < len(parts):
                kind = parts[index + 1]
                try:
                    value = int(parts[index + 2])
                except ValueError:
                    continue
                if kind == "cp":
                    result["score"] = value
                elif kind == "mate":
                    distance = min(abs(value), 500)
                    score = MATE_SCORE - 2 * distance
                    result["score"] = score if value > 0 else -score
        return result

    def choose(
        self,
        position: Position,
        history: RuleHistory,
        depth: int,
        node_limit: Optional[int] = None,
    ) -> MoveDecision:
        self._start()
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
            if line.startswith("info "):
                parsed = self._parse_info(line)
                if "depth" in parsed:
                    last_info = parsed
                continue
            if line.startswith("bestmove "):
                parts = line.split()
                if len(parts) < 2 or parts[1] in ("(none)", "none", "0000"):
                    return MoveDecision(None, None)
                coordinate = parts[1]
                move: Optional[Move] = next(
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

    def score_root_moves(
        self,
        position: Position,
        history: RuleHistory,
        moves: list[Move],
        depth: int,
    ) -> dict[Move, int]:
        scores = {}
        for move in moves:
            child = Position.from_fen(position.fen())
            child_history = history.copy()
            captured = child.piece_at(move.to_square)
            child.push(move)
            child_history.record_move(child, move, captured)
            decision = self.choose(child, child_history, depth)
            if decision.record is not None:
                scores[move] = -int(decision.record.score)
        return scores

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
