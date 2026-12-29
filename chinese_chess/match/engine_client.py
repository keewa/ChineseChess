from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence, Tuple

from chinese_chess.paths import PROJECT_ROOT


class EngineEvent(NamedTuple):
    kind: str
    line: str
    search_id: Optional[int] = None


_IDLE = "idle"
_RUNNING = "running"
_STOPPING = "stopping"


class EngineClient:
    def __init__(
        self,
        startup_timeout: float = 5.0,
        nnue_model: Optional[Path] = None,
        transposition_size_log: Optional[int] = None,
        active_transposition_size_log: Optional[int] = None,
        threads: int = 1,
        share_transposition: bool = False,
    ) -> None:
        if threads < 1:
            raise ValueError("threads must be at least 1")
        self.startup_timeout = startup_timeout
        self.nnue_model: Optional[Path] = None
        self.transposition_size_log = transposition_size_log
        self.active_transposition_size_log = active_transposition_size_log
        self.threads = threads
        self.share_transposition = bool(share_transposition)
        self._process_threads: Optional[int] = None
        self._messages: "queue.Queue[Optional[str]]" = queue.Queue()
        self._state = _IDLE
        self._discard_active = False
        self._stop_pending = False
        self._next_search_id = 0
        self._active_search_id: Optional[int] = None
        self._pending_search: Optional[
            Tuple[int, Tuple[str, ...], int, Optional[float], str, Optional[str]]
        ] = None
        self._closed = True
        self.natural_limit_enabled = True
        self.process = None
        self._reader = None
        self._start_process(
            Path(nnue_model).resolve()
            if nnue_model is not None
            else None
        )

    def _start_process(self, nnue_model: Optional[Path]) -> None:
        self._messages: "queue.Queue[Optional[str]]" = queue.Queue()
        self._state = _IDLE
        self._discard_active = False
        self._stop_pending = False
        self._active_search_id = None
        self._pending_search: Optional[
            Tuple[int, Tuple[str, ...], int, Optional[float], str, Optional[str]]
        ] = None
        self._closed = False
        self.nnue_model = nnue_model
        self._process_threads = self.threads

        creation_flags = 0
        if os.name == "nt":
            creation_flags = subprocess.CREATE_NO_WINDOW
        command = [sys.executable, "-m", "chinese_chess.match.ucci"]
        if nnue_model is not None:
            command.extend(["--nnue-model", str(nnue_model)])
        if self.transposition_size_log is not None:
            command.extend(
                ["--table-capacity-log", str(self.transposition_size_log)]
            )
        if self.active_transposition_size_log is not None:
            command.extend(
                ["--table-size-log", str(self.active_transposition_size_log)]
            )
        command.extend(["--threads", str(self.threads)])
        if self.share_transposition:
            command.append("--share-transposition")
        self.process = subprocess.Popen(
            command,
            cwd=str(PROJECT_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            creationflags=creation_flags,
        )
        self._reader = threading.Thread(
            target=self._read_output,
            args=(self._messages,),
            daemon=True,
        )
        self._reader.start()

        try:
            self.send("ucci")
            self._wait_for("ucciok", self.startup_timeout)
            self.send("isready")
            self._wait_for("readyok", self.startup_timeout)
            if not self.natural_limit_enabled:
                self.send("setoption naturallimit false")
        except Exception:
            self.close()
            raise

    @property
    def searching(self) -> bool:
        return self._state != _IDLE

    def _read_output(
        self,
        messages: "queue.Queue[Optional[str]]",
    ) -> None:
        assert self.process is not None
        assert self.process.stdout is not None
        for line in self.process.stdout:
            messages.put(line.rstrip("\r\n"))
        messages.put(None)

    def set_natural_limit(self, enabled: bool) -> None:
        if self._closed:
            raise RuntimeError("engine process is closed")
        self.natural_limit_enabled = enabled
        self.send(
            "setoption naturallimit {}".format("true" if enabled else "false")
        )

    def send(self, command: str) -> None:
        if self._closed or self.process.stdin is None:
            raise RuntimeError("engine process is closed")
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def _wait_for(self, expected: str, timeout: float) -> None:
        received = []
        while True:
            try:
                line = self._messages.get(timeout=timeout)
            except queue.Empty as exc:
                raise TimeoutError(
                    "engine startup timed out after: {}".format(received)
                ) from exc
            if line is None:
                raise RuntimeError("engine exited during startup")
            received.append(line)
            if line == expected:
                return

    def start_search(
        self,
        moves: Sequence[str],
        depth: int = 3,
        time_limit: Optional[float] = None,
        mate_policy: str = "shortest",
        fen: Optional[str] = None,
    ) -> int:
        self._next_search_id += 1
        search = (
            self._next_search_id,
            tuple(moves),
            depth,
            time_limit,
            mate_policy,
            fen,
        )
        if self._state == _IDLE:
            self._launch_search(search)
            return search[0]
        if self._state == _RUNNING:
            self._pending_search = search
            self._discard_active = True
            self._stop_pending = False
            self._state = _STOPPING
            self.send("stop")
            return search[0]
        self._pending_search = search
        self._discard_active = True
        self._stop_pending = False
        return search[0]

    def set_threads(self, threads: int) -> None:
        if threads < 1:
            raise ValueError("threads must be at least 1")
        if threads == self.threads:
            return
        self.threads = threads
        if not self._closed and self._state == _IDLE:
            self._sync_threads()

    def _sync_threads(self) -> None:
        if self._process_threads == self.threads:
            return
        if self._closed:
            raise RuntimeError("engine process is closed")
        self.send("setoption threads {}".format(self.threads))
        self._process_threads = self.threads

    def set_position(
        self,
        moves: Sequence[str],
        fen: Optional[str] = None,
    ) -> None:
        if self._closed:
            raise RuntimeError("engine process is closed")
        position = (
            "position fen " + fen if fen is not None else "position startpos"
        )
        if moves:
            position += " moves " + " ".join(moves)
        self.send(position)

    def _launch_search(
        self,
        search: Tuple[
            int,
            Tuple[str, ...],
            int,
            Optional[float],
            str,
            Optional[str],
        ],
    ) -> None:
        search_id, moves, depth, time_limit, mate_policy, fen = search
        self._sync_threads()
        self.set_position(moves, fen)
        command = "go depth {}".format(depth)
        if time_limit is not None:
            command += " movetime {}".format(max(1, round(time_limit * 1000)))
        if mate_policy != "shortest":
            command += " matepolicy {}".format(mate_policy)
        self.send(command)
        self._state = _RUNNING
        self._discard_active = False
        self._active_search_id = search_id
        if self._stop_pending:
            self._stop_pending = False
            self._state = _STOPPING
            self.send("stop")

    def stop_search(self) -> None:
        if self._state == _IDLE:
            return
        if self._pending_search is not None:
            self._stop_pending = True
            return
        if self._state == _RUNNING:
            self._discard_active = False
            self._state = _STOPPING
            self.send("stop")

    def cancel_search(self) -> None:
        self._pending_search = None
        self._stop_pending = False
        if self._state == _IDLE:
            return
        self._discard_active = True
        if self._state == _RUNNING:
            self._state = _STOPPING
            self.send("stop")

    def new_game(self) -> None:
        if not self._closed:
            self.send("ucinewgame")

    def request_root_candidates(
        self,
        seed: int,
        margin: int,
        candidate_limit: int,
        start_ply: int,
        end_ply: int,
        direct: bool = False,
    ) -> None:
        if self._closed:
            raise RuntimeError("engine process is closed")
        if self._state != _IDLE:
            raise RuntimeError("engine is busy")
        self._sync_threads()
        command = (
            "rootcandidates seed {} margin {} limit {} start {} end {}".format(
                int(seed),
                int(margin),
                int(candidate_limit),
                int(start_ply),
                int(end_ply),
            )
        )
        if direct:
            command += " direct 1"
        self.send(command)

    def set_evaluator(self, nnue_model: Optional[Path]) -> None:
        if self._closed:
            raise RuntimeError("engine process is closed")
        model_path = (
            Path(nnue_model).resolve()
            if nnue_model is not None
            else None
        )
        if model_path is not None:
            if not model_path.is_file():
                raise FileNotFoundError(
                    "NNUE model does not exist: {}".format(model_path)
                )
            from ..nnue import load_model

            load_model(model_path)
        self._stop_process()
        try:
            self._start_process(model_path)
        except Exception:
            self._closed = True
            raise

    def poll_events(self) -> List[EngineEvent]:
        events = []
        while True:
            try:
                line = self._messages.get_nowait()
            except queue.Empty:
                break
            if line is None:
                if not self._closed:
                    events.append(EngineEvent("error", "engine process exited"))
                break
            if line.startswith("bestmove ") or line == "nobestmove":
                if self._state == _IDLE:
                    events.append(
                        EngineEvent(
                            "error",
                            "info string error: unexpected engine result: {}".format(
                                line
                            ),
                        )
                    )
                    continue
                search_id = self._active_search_id
                discard = self._discard_active
                self._active_search_id = None
                self._discard_active = False
                self._state = _IDLE
                if not discard:
                    events.append(EngineEvent("bestmove", line, search_id))
                if self._pending_search is not None:
                    pending = self._pending_search
                    self._pending_search = None
                    self._launch_search(pending)
            elif line.startswith("info depth "):
                if self._state != _IDLE and not self._discard_active:
                    events.append(
                        EngineEvent("info", line, self._active_search_id)
                    )
            elif line.startswith("info string error:"):
                events.append(EngineEvent("error", line))
            elif line.startswith("rootcandidate "):
                events.append(EngineEvent("rootcandidate", line))
            elif line == "rootcandidatesok":
                events.append(EngineEvent("rootcandidates", line))
        return events

    def _stop_process(self) -> None:
        process = self.process
        if process is not None and process.poll() is None:
            try:
                if process.stdin is not None:
                    process.stdin.write("quit\n")
                    process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
        if self._reader is not None and self._reader.is_alive():
            self._reader.join(timeout=1.0)
        if process is not None:
            for stream in (
                process.stdin,
                process.stdout,
                process.stderr,
            ):
                if stream is not None and not stream.closed:
                    stream.close()
        self.process = None
        self._state = _IDLE
        self._discard_active = False
        self._stop_pending = False
        self._active_search_id = None
        self._pending_search = None
        self._process_threads = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_process()
