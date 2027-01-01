from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

from chinese_chess.core.layout import RED
from chinese_chess.core.position import Position
from chinese_chess.core.rules import RuleHistory
from chinese_chess.match.engine_client import EngineClient


DEFAULT_ENGINE_DEPTH = 14
DEFAULT_ENGINE_THREADS = 2
MIN_ENGINE_DEPTH = 1
MIN_ENGINE_THREADS = 1
MAX_ENGINE_DEPTH = 64
NEXT_MOVE_DELAY = 0.12


@dataclass(frozen=True)
class StudyEngineStatus:
    continuous: bool
    searching: bool
    depth: int
    threads: int
    score: Optional[int]
    error: str
    terminal: Optional[str] = None
    resolution: Optional[str] = None


class StudyEngine:
    """Runs the shared traditional UCCI search for the current study position."""

    def __init__(
        self,
        engine_factory: Callable[..., object] = EngineClient,
        depth: int = DEFAULT_ENGINE_DEPTH,
        threads: int = DEFAULT_ENGINE_THREADS,
    ) -> None:
        self._engine_factory = engine_factory
        self._engine: Optional[object] = None
        self._depth = max(MIN_ENGINE_DEPTH, min(MAX_ENGINE_DEPTH, depth))
        self._threads = max(MIN_ENGINE_THREADS, threads)
        self._continuous = False
        self._search_id: Optional[int] = None
        self._search_red_to_move = True
        self._score: Optional[int] = None
        self._score_by_key: Dict[str, int] = {}
        self._terminal: Optional[str] = None
        self._terminal_by_key: Dict[str, Optional[str]] = {}
        self._resolution: Optional[str] = None
        self._resolution_by_key: Dict[str, Optional[str]] = {}
        self._search_key = ""
        self._error = ""
        self._next_search_at: Optional[float] = None
        self._closed = False

    def status(self) -> StudyEngineStatus:
        return StudyEngineStatus(
            continuous=self._continuous,
            searching=self._search_id is not None,
            depth=self._depth,
            threads=self._threads,
            score=self._score,
            error=self._error,
            terminal=self._terminal,
            resolution=self._resolution,
        )

    def _ensure_engine(self) -> object:
        if self._engine is None:
            try:
                engine = self._engine_factory(
                    threads=self._threads,
                )
            except TypeError:
                engine = self._engine_factory()
            set_natural_limit = getattr(engine, "set_natural_limit", None)
            if set_natural_limit is not None:
                set_natural_limit(False)
            set_threads = getattr(engine, "set_threads", None)
            if set_threads is not None:
                set_threads(self._threads)
            self._engine = engine
        else:
            set_threads = getattr(self._engine, "set_threads", None)
            if set_threads is not None:
                set_threads(self._threads)
        return self._engine

    def prepare(self) -> bool:
        if self._closed:
            return False
        if self._engine is not None:
            return True
        try:
            self._ensure_engine()
        except Exception as exc:
            self._error = str(exc) or "引擎不可用"
            return False
        self._error = ""
        return True

    def _cancel_active(self) -> None:
        engine = self._engine
        if engine is not None and self._search_id is not None:
            try:
                engine.cancel_search()
            except (OSError, RuntimeError):
                pass
        self._search_id = None

    @staticmethod
    def _rule_history(
        source: object,
    ) -> RuleHistory:
        if isinstance(source, str):
            return RuleHistory(Position.from_fen(source))
        if isinstance(source, RuleHistory):
            return source
        raise TypeError("study search requires a FEN or rule history")

    @staticmethod
    def _position_key(source: object) -> str:
        if isinstance(source, str):
            return source
        if isinstance(source, RuleHistory):
            return "{}|{}".format(
                source.root_fen,
                "".join(source.entries_to_coordinates()),
            )
        return ""

    def restore_score(self, source: object) -> None:
        key = self._position_key(source)
        self._score = self._score_by_key.get(key)
        self._terminal = self._terminal_by_key.get(key)
        self._resolution = self._resolution_by_key.get(key)

    def reset_scores(self) -> None:
        self._score_by_key.clear()
        self._terminal_by_key.clear()
        self._resolution_by_key.clear()
        self._score = None
        self._terminal = None
        self._resolution = None

    def _start_search(self, source: object) -> bool:
        if self._search_id is not None:
            return False
        history = self._rule_history(source)
        self._search_key = self._position_key(history)
        try:
            engine = self._ensure_engine()
            self._search_red_to_move = history.current_key.side == RED
            self._search_id = int(
                engine.start_search(
                    history.entries_to_coordinates(),
                    depth=self._depth,
                    fen=history.root_fen,
                )
            )
        except Exception as exc:
            self._search_id = None
            self._continuous = False
            self._next_search_at = None
            self._error = str(exc) or "引擎不可用"
            return False
        self._error = ""
        self._score = None
        self._terminal = None
        self._resolution = None
        self._next_search_at = None
        return True

    def request_move(self, source: object) -> bool:
        self._continuous = False
        return self._start_search(source)

    def toggle_continuous(self, source: object) -> bool:
        if self._continuous:
            self.stop()
            return False
        self._continuous = True
        self._error = ""
        self._next_search_at = None
        self._start_search(source)
        return self._continuous

    def stop(self) -> None:
        self._continuous = False
        self._next_search_at = None
        self._cancel_active()

    def interrupt(self, *, clear_score: bool = True) -> None:
        self.stop()
        if clear_score:
            self._score = None
            self._terminal = None
            self._resolution = None
        self._error = ""

    def change_depth(
        self,
        delta: int,
        now: float,
    ) -> bool:
        depth = max(
            MIN_ENGINE_DEPTH,
            min(MAX_ENGINE_DEPTH, self._depth + delta),
        )
        if depth == self._depth:
            return False
        self._depth = depth
        if self._search_id is not None:
            self._cancel_active()
            if self._continuous:
                self._next_search_at = now
        return True

    def change_threads(
        self,
        delta: int,
        now: float,
    ) -> bool:
        threads = max(MIN_ENGINE_THREADS, self._threads + delta)
        if threads == self._threads:
            return False
        self._threads = threads
        set_threads = (
            getattr(self._engine, "set_threads", None)
            if self._engine is not None
            else None
        )
        if set_threads is not None:
            set_threads(threads)
        if self._search_id is not None:
            self._cancel_active()
            if self._continuous:
                self._next_search_at = now
        return True

    def report_error(self, message: str) -> None:
        self._continuous = False
        self._search_id = None
        self._next_search_at = None
        self._error = message

    def poll(self, source: object, now: float) -> Optional[str]:
        engine = self._engine
        if engine is not None and self._search_id is not None:
            try:
                events = engine.poll_events()
            except Exception as exc:
                self.report_error(str(exc) or "引擎不可用")
                events = []
            for event in events:
                if event.kind == "error":
                    self.report_error(event.line)
                    break
                if event.search_id != self._search_id:
                    continue
                if event.kind == "info":
                    self._read_info(event.line)
                elif event.kind == "bestmove":
                    self._search_id = None
                    parts = event.line.split()
                    move = parts[1] if len(parts) >= 2 else ""
                    if move in ("", "none", "nobestmove"):
                        self.report_error("无合法着法")
                        break
                    if self._continuous:
                        self._next_search_at = now + NEXT_MOVE_DELAY
                    return move
        if (
            self._continuous
            and self._search_id is None
            and not self._error
            and self._next_search_at is not None
            and now >= self._next_search_at
        ):
            self._next_search_at = None
            self._start_search(source)
        return None

    def _read_info(self, line: str) -> None:
        parts = line.split()
        if "score" in parts:
            index = parts.index("score")
            value_index = index + 2 if (
                index + 2 < len(parts) and parts[index + 1] == "cp"
            ) else index + 1
            if value_index < len(parts):
                try:
                    score = int(parts[value_index])
                except ValueError:
                    pass
                else:
                    self._score = (
                        score if self._search_red_to_move else -score
                    )
                    terminal = None
                    resolution = None
                    if "terminal" in parts:
                        terminal_index = parts.index("terminal")
                        if terminal_index + 1 < len(parts):
                            terminal = parts[terminal_index + 1]
                    if "resolution" in parts:
                        resolution_index = parts.index("resolution")
                        if resolution_index + 1 < len(parts):
                            resolution = parts[resolution_index + 1]
                    self._terminal = terminal
                    self._resolution = resolution
                    if self._search_key:
                        self._score_by_key[self._search_key] = self._score
                        self._terminal_by_key[self._search_key] = terminal
                        self._resolution_by_key[self._search_key] = resolution

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.stop()
        if self._engine is not None:
            self._engine.close()
