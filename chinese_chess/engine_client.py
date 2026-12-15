from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence, Tuple


class EngineEvent(NamedTuple):
    kind: str
    line: str


class EngineClient:
    def __init__(self, startup_timeout: float = 5.0) -> None:
        self._messages: "queue.Queue[Optional[str]]" = queue.Queue()
        self._searching = False
        self._suppress_output = False
        self._pending_search: Optional[
            Tuple[Tuple[str, ...], int, Optional[float]]
        ] = None
        self._closed = False

        project_root = Path(__file__).resolve().parent.parent
        creation_flags = 0
        if os.name == "nt":
            creation_flags = subprocess.CREATE_NO_WINDOW
        self.process = subprocess.Popen(
            [sys.executable, "-m", "chinese_chess.ucci"],
            cwd=str(project_root),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            creationflags=creation_flags,
        )
        self._reader = threading.Thread(target=self._read_output, daemon=True)
        self._reader.start()

        try:
            self.send("ucci")
            self._wait_for("ucciok", startup_timeout)
            self.send("isready")
            self._wait_for("readyok", startup_timeout)
        except Exception:
            self.close()
            raise

    @property
    def searching(self) -> bool:
        return self._searching

    def _read_output(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self._messages.put(line.rstrip("\r\n"))
        self._messages.put(None)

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
    ) -> None:
        search = (tuple(moves), depth, time_limit)
        if self._searching:
            self._pending_search = search
            self._suppress_output = True
            self.send("stop")
            return
        self._launch_search(search)

    def _launch_search(
        self,
        search: Tuple[Tuple[str, ...], int, Optional[float]],
    ) -> None:
        moves, depth, time_limit = search
        position = "position startpos"
        if moves:
            position += " moves " + " ".join(moves)
        self.send(position)
        command = "go depth {}".format(depth)
        if time_limit is not None:
            command += " movetime {}".format(max(1, round(time_limit * 1000)))
        self.send(command)
        self._searching = True
        self._suppress_output = False

    def cancel_search(self) -> None:
        self._pending_search = None
        if self._searching:
            self._suppress_output = False
            self.send("stop")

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
                self._searching = False
                if self._suppress_output:
                    self._suppress_output = False
                    if self._pending_search is not None:
                        pending = self._pending_search
                        self._pending_search = None
                        self._launch_search(pending)
                    continue
                events.append(EngineEvent("bestmove", line))
            elif line.startswith("info depth "):
                if not self._suppress_output:
                    events.append(EngineEvent("info", line))
            elif line.startswith("info string error:"):
                events.append(EngineEvent("error", line))
        return events

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.process.poll() is None:
            try:
                if self.process.stdin is not None:
                    self.process.stdin.write("quit\n")
                    self.process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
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
