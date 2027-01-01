from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from chinese_chess.match.diagnostics import SearchTrace, build_diagnostic_report
from chinese_chess.match.engine_client import EngineClient, EngineEvent
from chinese_chess.core.layout import BLACK, BOARD_WIDTH, PIECES_PER_SIDE, RED
from chinese_chess.core.notation import ChineseMove, translate_move, translate_move_sequence
from chinese_chess.openings.game_file import Opening, load_single_opening
from chinese_chess.openings.play_book import DEFAULT_PLAY_BOOK_PATH, PlayBook, PlayBookChoice
from chinese_chess.paths import DEFAULT_NNUE_MODEL
from chinese_chess.core.position import Move, Position, START_FEN
from chinese_chess.search.root_perturbation import (
    ROOT_PERTURBATION_WINDOW_PLIES,
    RootPerturbationConfig,
    RootPerturbationEvent,
    should_trigger,
)
from chinese_chess.core.rules import (
    GAME_REPETITION_LIMIT,
    LONG_CHECK_LOSS,
    LONG_CHASE_LOSS,
    MUTUAL_CHECK_DRAW,
    MUTUAL_LONG_ATTACK_DRAW,
    NATURAL_LIMIT_DRAW,
    NO_LEGAL_MOVES,
    REPETITION_DRAW,
    RULESET_SIMPLIFIED,
    RuleDecision,
    RuleHistory,
    judge_simplified_rules,
)
from ..search import MATE_POLICY_FIRST, MATE_SCORE, mate_distance

DEFAULT_SEARCH_DEPTH = 8
DEFAULT_SEARCH_THREADS = 2
DEFAULT_TIME_LIMIT = 0
MIN_SEARCH_DEPTH = 0
MIN_SEARCH_THREADS = 1
MAX_SEARCH_DEPTH = 64


class _GameSnapshot(NamedTuple):
    position_fen: str
    history: Tuple[str, ...]
    notation: Tuple[ChineseMove, ...]
    last_move: Optional[Move]
    engine_info: Dict[str, object]
    side_scores: Dict[int, Optional[int]]
    side_terminals: Dict[int, Optional[str]]
    side_resolutions: Dict[int, Optional[str]]
    search_root_fen: str
    search_side: int
    search_traces: Tuple[SearchTrace, ...]
    status: str
    awaiting_engine: bool
    rule_decision: Optional[RuleDecision]
    game_over: bool
    side_elapsed: Dict[int, float]
    side_time_checkpoints: Tuple[Tuple[float, float], ...]
    redo_steps: Tuple[MoveStep, ...]
    variation_events: Tuple[RootPerturbationEvent, ...] = ()


class MoveStep(NamedTuple):
    move: Move
    captured_piece: Optional[int]

def _parse_info(line: str) -> Dict[str, object]:
    parts = line.split()
    info: Dict[str, object] = {}
    for key in ("depth", "score", "nodes", "time"):
        if key in parts:
            index = parts.index(key)
            if index + 1 < len(parts):
                try:
                    info[key] = int(parts[index + 1])
                except ValueError:
                    pass
    if "pv" in parts:
        info["pv"] = parts[parts.index("pv") + 1 :]
    if "terminal" in parts:
        index = parts.index("terminal")
        if index + 1 < len(parts):
            info["terminal"] = parts[index + 1]
    if "resolution" in parts:
        index = parts.index("resolution")
        if index + 1 < len(parts):
            info["resolution"] = parts[index + 1]
    return info
def _engine_info_from_search_line(
    line: str,
    root_fen: str,
) -> Dict[str, object]:
    info = _parse_info(line)
    raw_pv = info.get("pv", [])
    if raw_pv:
        root = Position.from_fen(root_fen)
        info["pv_cn"] = translate_move_sequence(root, raw_pv)
    return info


class MatchSession:
    def __init__(
        self,
        effects: object,
        clock: Optional[object] = None,
        engine: Optional[EngineClient] = None,
        nnue_model: Optional[Path] = None,
        opening_book_path: Optional[Path] = None,
        opening_book: Optional[PlayBook] = None,
    ) -> None:
        self.effects = effects
        self.clock = clock or time.perf_counter
        if nnue_model is not None:
            self.nnue_model = Path(nnue_model).resolve()
            if not self.nnue_model.is_file():
                raise FileNotFoundError(f"NNUE model does not exist: {self.nnue_model}")
        elif DEFAULT_NNUE_MODEL.is_file():
            self.nnue_model = DEFAULT_NNUE_MODEL.resolve()
        else:
            self.nnue_model = None
        self._provided_engine = engine
        self.engine = (
            engine
            if engine is not None
            else EngineClient(
                threads=DEFAULT_SEARCH_THREADS,
            )
        )
        self.engines: Dict[int, object] = {BLACK: self.engine}
        self._applied_evaluator = {BLACK: "baseline"}
        if engine is not None:
            self.engines[RED] = engine
            self._applied_evaluator[RED] = "baseline"
        self.side_is_computer = {RED: False, BLACK: True}
        self.side_evaluator = {RED: "baseline", BLACK: "baseline"}
        self.search_depths = {RED: DEFAULT_SEARCH_DEPTH, BLACK: DEFAULT_SEARCH_DEPTH}
        self.search_threads = {
            RED: DEFAULT_SEARCH_THREADS,
            BLACK: DEFAULT_SEARCH_THREADS,
        }
        self.side_scores: Dict[int, Optional[int]] = {RED: None, BLACK: None}
        self.side_terminals: Dict[int, Optional[str]] = {
            RED: None,
            BLACK: None,
        }
        self.side_resolutions: Dict[int, Optional[str]] = {
            RED: None,
            BLACK: None,
        }
        self._engine_search_id: Optional[int] = None
        self._active_engine_side: Optional[int] = None
        self.board_flipped = False
        self.paused = False
        self.time_limit = DEFAULT_TIME_LIMIT
        self.side_elapsed: Dict[int, float] = {RED: 0.0, BLACK: 0.0}
        self.side_time_checkpoints: List[Tuple[float, float]] = [(0.0, 0.0)]
        self.turn_started_at: Optional[float] = None
        self.game_timer_started = False
        self._opening_book_rng = random.Random()
        self.opening_book: Optional[PlayBook] = opening_book
        if self.opening_book is None and opening_book_path is not None:
            try:
                self.opening_book = PlayBook.load(Path(opening_book_path))
            except (OSError, ValueError):
                self.opening_book = None
        self.opening_book_enabled = self.opening_book is not None
        self.variation_enabled = True
        self.variation_config = RootPerturbationConfig(enabled=True)
        self.variation_seed = random.SystemRandom().getrandbits(64)
        self.variation_events: List[RootPerturbationEvent] = []
        self._pending_variation_move: Optional[Move] = None
        self._pending_variation_event: Optional[RootPerturbationEvent] = None
        self._pending_variation_side: Optional[int] = None
        self._variation_window_start: Optional[int] = None
        self._variation_window_end: Optional[int] = None
        self._opening_book_used = False
        self.copy_button_text = "复制诊断"
        self.loaded_game: Optional[Opening] = None
        self.reset_game()

    def _engine_for(self, side: int) -> object:
        engine = self.engines.get(side)
        if engine is not None:
            return engine
        mode = self.side_evaluator[side]
        model = self.nnue_model if mode == "nnue" else None
        engine = EngineClient(
            nnue_model=model,
            threads=self.search_threads[side],
        )
        self.engines[side] = engine
        self._applied_evaluator[side] = mode
        return engine

    def _cancel_current_search(self) -> None:
        side = self._active_engine_side
        if side is not None:
            self.side_scores[side] = None
            self.side_terminals[side] = None
            self.side_resolutions[side] = None
            engine = self.engines.get(side)
            if engine is not None:
                engine.cancel_search()
        self.awaiting_engine = False
        self._engine_search_id = None
        self._active_engine_side = None
        self._pending_variation_move = None
        self._pending_variation_event = None
        self._pending_variation_side = None
        self._variation_window_start = None
        self._variation_window_end = None
        self._opening_book_used = False
        self.current_search_trace = None
        self.engine_info = {}

    def _stop_current_search(self) -> None:
        side = self._active_engine_side
        if side is not None:
            self.engines[side].stop_search()

    def _start_clock(self) -> None:
        if (
            self.turn_started_at is None
            and not self.paused
            and not self.game_over
        ):
            self.turn_started_at = self.clock()

    def _start_turn_timer(self) -> None:
        if (
            self.game_timer_started
            and not self.side_is_computer[self.position.side]
        ):
            self._start_clock()

    def _freeze_turn_timer(self) -> None:
        if self.turn_started_at is None:
            return
        elapsed = max(0.0, self.clock() - self.turn_started_at)
        self.side_elapsed[self.position.side] += elapsed
        self.turn_started_at = None

    def _record_time_checkpoint(self) -> None:
        self.side_time_checkpoints.append(
            (
                self.side_elapsed[RED],
                self.side_elapsed[BLACK],
            )
        )

    def _current_side_time(self, side: int) -> float:
        elapsed = self.side_elapsed[side]
        if (
            side == self.position.side
            and self.turn_started_at is not None
            and not self.paused
            and not self.game_over
        ):
            elapsed += max(
                0.0,
                self.clock() - self.turn_started_at,
            )
        return max(0.0, elapsed)

    def _adjust_side_depth(self, side: int, delta: int) -> None:
        self.set_side_depth(side, self.search_depths[side] + delta)

    def _adjust_side_threads(self, side: int, delta: int) -> None:
        self.set_side_threads(side, self.search_threads[side] + delta)

    def toggle_pause(self) -> None:
        if self.game_over:
            return
        if self.paused:
            self.paused = False
            self._start_turn_timer()
            self._maybe_start_computer_search()
            return
        self.paused = True
        self._freeze_turn_timer()
        if self.awaiting_engine:
            self._stop_current_search()

    def _decision_is_checkmate(self, decision: RuleDecision) -> bool:
        return (
            decision.reason == NO_LEGAL_MOVES
            and decision.loser is not None
            and self.position.is_in_check(decision.loser)
        )

    def _terminal_callout_text(self, decision: RuleDecision) -> str:
        if self._decision_is_checkmate(decision):
            return "绝杀"
        if decision.reason == NO_LEGAL_MOVES:
            return "困毙"
        if decision.is_draw:
            return "和棋"
        return "红胜" if decision.loser == BLACK else "黑胜"

    def _sync_terminal_callout(
        self,
        started_ms: Optional[int] = None,
    ) -> None:
        if not self.game_over or self.rule_decision is None:
            self.effects.clear_callout()
            return
        self.effects.show_callout(
            self._terminal_callout_text(self.rule_decision),
            started_ms,
        )

    def _reset_variation_state(self) -> None:
        self.variation_seed = random.SystemRandom().getrandbits(64)
        self.variation_events = []
        self._pending_variation_move = None
        self._pending_variation_event = None
        self._pending_variation_side = None

    def reset_game(self) -> None:
        self._cancel_current_search()
        for engine in self.engines.values():
            new_game = getattr(engine, "new_game", None)
            if new_game is not None:
                new_game()
        self.effects.clear_callout()
        self.effects.clear_capture_effects()
        self.effects.clear_landing_effects()
        self.effects.clear_scheduled_sounds()
        self.effects.clear_replay_motion()
        self.effects.clear_attention_marks()
        self.position = Position.from_fen(START_FEN)
        self.rule_history = RuleHistory(self.position)
        self.rule_set = RULESET_SIMPLIFIED
        self.rule_decision: Optional[RuleDecision] = None
        self.game_over = False
        self.legal_moves = self.position.legal_moves()
        self.history: List[str] = []
        self.history_notation: List[ChineseMove] = []
        self.selected: Optional[Tuple[int, int]] = None
        self.selected_targets: List[Move] = []
        self.last_move: Optional[Move] = None
        self.awaiting_engine = False
        self.engine_info: Dict[str, object] = {}
        self.side_scores = {RED: None, BLACK: None}
        self.side_terminals = {RED: None, BLACK: None}
        self.side_resolutions = {RED: None, BLACK: None}
        self.search_root_fen = START_FEN
        self.search_side = RED
        self.search_traces: List[SearchTrace] = []
        self.current_search_trace: Optional[SearchTrace] = None
        self.redo_stack: List[_GameSnapshot] = []
        self.copy_button_text = "复制诊断"
        self.loaded_game = None
        self.status = ""
        self.side_elapsed = {RED: 0.0, BLACK: 0.0}
        self.side_time_checkpoints = [(0.0, 0.0)]
        self.turn_started_at = None
        self.game_timer_started = False
        self._reset_variation_state()
        self.effects.reset_history_view()
        self._maybe_start_computer_search()

    def load_game_file(self, path: Optional[Path] = None) -> bool:
        selected = self.effects.choose_game_file() if path is None else path
        if selected is None:
            return False
        try:
            opening = load_single_opening(selected)
            self._load_opening(opening)
        except (OSError, ValueError) as exc:
            self.status = "载入失败：{}".format(exc)
            return False
        return True

    def _load_opening(self, opening: Opening) -> None:
        if Position.from_fen(opening.fen).fen() != START_FEN:
            raise ValueError("首版只支持标准初始局面")

        position = Position.from_fen(START_FEN)
        rule_history = RuleHistory(position)
        coordinates = []
        notation = []
        last_move: Optional[Move] = None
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
                raise ValueError("非法着法：{}".format(coordinate))
            notation.append(translate_move(position, coordinate))
            captured = position.piece_at(move.to_square)
            position.push(move)
            rule_history.record_move(
                position,
                move,
                captured,
            )
            coordinates.append(coordinate)
            last_move = move

        legal_moves = position.legal_moves()
        if not legal_moves:
            decision = RuleDecision(NO_LEGAL_MOVES, position.side)
        else:
            decision = judge_simplified_rules(
                position,
                rule_history,
                GAME_REPETITION_LIMIT,
            )

        self._cancel_current_search()
        self.effects.clear_callout()
        self.effects.clear_capture_effects()
        self.effects.clear_landing_effects()
        self.effects.clear_scheduled_sounds()
        self.effects.clear_replay_motion()
        self.effects.clear_attention_marks()
        self.position = position
        self.rule_history = rule_history
        self.rule_set = RULESET_SIMPLIFIED
        self.rule_decision = decision
        self.game_over = decision is not None
        self.legal_moves = legal_moves
        self.history = coordinates
        self.history_notation = notation
        self.selected = None
        self.selected_targets = []
        self.last_move = last_move
        self.awaiting_engine = False
        self.engine_info = {}
        self.side_scores = {RED: None, BLACK: None}
        self.side_terminals = {RED: None, BLACK: None}
        self.side_resolutions = {RED: None, BLACK: None}
        self.search_root_fen = position.fen()
        self.search_side = position.side
        self.search_traces = []
        self.current_search_trace = None
        self.redo_stack = []
        self.copy_button_text = "复制诊断"
        self.loaded_game = opening
        self.side_elapsed = {RED: 0.0, BLACK: 0.0}
        self.side_time_checkpoints = [
            (0.0, 0.0)
            for _ in range(len(coordinates) + 1)
        ]
        self.turn_started_at = None
        self.game_timer_started = False
        self._reset_variation_state()
        self.effects.reset_history_view()
        if decision is not None:
            self.status = self._rule_status(decision)
            self._sync_terminal_callout()
        else:
            if not self.side_is_computer[position.side]:
                self.status = "已载入：{} · 红方走棋".format(opening.name)
            else:
                self._maybe_start_computer_search()

    def _restore_search_display(self, history: Sequence[str]) -> None:
        history_key = tuple(history)
        side_scores: Dict[int, Optional[int]] = {RED: None, BLACK: None}
        side_terminals: Dict[int, Optional[str]] = {
            RED: None,
            BLACK: None,
        }
        side_resolutions: Dict[int, Optional[str]] = {
            RED: None,
            BLACK: None,
        }
        for side in (RED, BLACK):
            for trace in reversed(self.search_traces):
                prefix = trace.history_prefix
                if (
                    trace.side != side
                    or len(prefix) > len(history_key)
                    or history_key[: len(prefix)] != prefix
                    or not trace.info_lines
                ):
                    continue
                for line in reversed(trace.info_lines):
                    info = _parse_info(line)
                    score = info.get("score")
                    if score is not None:
                        side_scores[side] = int(score)
                        terminal = info.get("terminal")
                        side_terminals[side] = (
                            str(terminal)
                            if terminal is not None
                            else None
                        )
                        resolution = info.get("resolution")
                        side_resolutions[side] = (
                            str(resolution)
                            if resolution is not None
                            else None
                        )
                        break
                if side_scores[side] is not None:
                    break
        self.side_scores = side_scores
        self.side_terminals = side_terminals
        self.side_resolutions = side_resolutions
        selected: Optional[SearchTrace] = None
        for trace in reversed(self.search_traces):
            if trace.info_lines and trace.history_prefix == history_key:
                selected = trace
                break
        if selected is None:
            for trace in reversed(self.search_traces):
                if (
                    trace.info_lines
                    and trace.best_move not in (None, "none")
                    and trace.history_prefix + (trace.best_move,) == history_key
                ):
                    selected = trace
                    break
        if selected is None:
            self.engine_info = {}
            self.search_root_fen = self.position.fen()
            self.search_side = self.position.side
            return
        self.engine_info = _engine_info_from_search_line(
            selected.info_lines[-1],
            selected.root_fen,
        )
        self.search_root_fen = selected.root_fen
        self.search_side = selected.side

    def undo_move(self) -> None:
        if not self.history:
            return
        self._freeze_turn_timer()
        remove_count = (
            2
            if self.position.side == RED and len(self.history) >= 2
            else 1
        )
        remaining = self.history[:-remove_count]

        position = Position.from_fen(START_FEN)
        history = []
        notation = []
        for coordinate in remaining:
            move = next(
                (
                    candidate
                    for candidate in position.legal_moves()
                    if candidate.coordinate() == coordinate
                ),
                None,
            )
            if move is None:
                break
            notation.append(translate_move(position, coordinate))
            position.push(move)
            history.append(coordinate)

        probe = Position.from_fen(position.fen())
        redo_steps = []
        for coordinate in self.history[-remove_count:]:
            move = next(
                (
                    candidate
                    for candidate in probe.legal_moves()
                    if candidate.coordinate() == coordinate
                ),
                None,
            )
            if move is None:
                break
            redo_steps.append(
                MoveStep(move, probe.piece_at(move.to_square))
            )
            probe.push(move)
        self.redo_stack.append(self._game_snapshot(tuple(redo_steps)))
        self._cancel_current_search()
        self.effects.clear_callout()
        self.effects.clear_capture_effects()
        self.effects.clear_replay_motion()

        self.position = position
        self.rule_history = RuleHistory.from_fen(START_FEN, history)
        self.rule_decision = None
        self.game_over = False
        self.legal_moves = position.legal_moves()
        self.history = history
        self.variation_events = [
            event
            for event in self.variation_events
            if event.ply <= len(history)
        ]
        self.history_notation = notation
        self.selected = None
        self.selected_targets = []
        self.last_move = None
        checkpoint_count = len(history) + 1
        self.side_time_checkpoints = self.side_time_checkpoints[
            :checkpoint_count
        ]
        red_time, black_time = self.side_time_checkpoints[-1]
        self.side_elapsed = {RED: red_time, BLACK: black_time}
        self.turn_started_at = None
        self.engine_info = {}
        self.search_root_fen = position.fen()
        self.search_side = position.side
        history_tuple = tuple(history)
        self.search_traces = [
            trace
            for trace in self.search_traces
            if history_tuple[: len(trace.history_prefix)] == trace.history_prefix
        ]
        self._restore_search_display(history_tuple)
        self.copy_button_text = "复制诊断"
        self.status = ""
        self.effects.reset_history_view()
        self.effects.replay(redo_steps, position, forward=False)
        if self.side_is_computer[self.position.side]:
            self.paused = True
        self._start_turn_timer()
        self._maybe_start_computer_search()

    def _game_snapshot(
        self,
        redo_steps: Sequence[MoveStep] = (),
    ) -> _GameSnapshot:
        return _GameSnapshot(
            self.position.fen(),
            tuple(self.history),
            tuple(self.history_notation),
            self.last_move,
            dict(self.engine_info),
            dict(self.side_scores),
            dict(self.side_terminals),
            dict(self.side_resolutions),
            self.search_root_fen,
            self.search_side,
            tuple(self.search_traces),
            self.status,
            self.awaiting_engine,
            self.rule_decision,
            self.game_over,
            dict(self.side_elapsed),
            tuple(self.side_time_checkpoints),
            tuple(redo_steps),
            tuple(self.variation_events),
        )

    def redo_move(self) -> None:
        if not self.redo_stack or self.awaiting_engine:
            return
        snapshot = self.redo_stack.pop()
        base_position = Position.from_fen(self.position.fen())
        probe = Position.from_fen(base_position.fen())
        for step in snapshot.redo_steps:
            move = next(
                (
                    candidate
                    for candidate in probe.legal_moves()
                    if candidate.coordinate() == step.move.coordinate()
                ),
                None,
            )
            if move is None or move != step.move:
                self.redo_stack.clear()
                return
            probe.push(step.move)
        if probe.fen() != snapshot.position_fen:
            self.redo_stack.clear()
            return
        self.effects.clear_callout()
        self.effects.clear_capture_effects()
        self.effects.clear_replay_motion()
        self.effects.clear_attention_marks()
        self.position = Position.from_fen(snapshot.position_fen)
        self.rule_history = RuleHistory.from_fen(
            START_FEN,
            snapshot.history,
        )
        self.rule_decision = snapshot.rule_decision
        self.game_over = snapshot.game_over
        self.legal_moves = self.position.legal_moves()
        self.history = list(snapshot.history)
        self.variation_events = list(snapshot.variation_events)
        self.history_notation = list(snapshot.notation)
        self.selected = None
        self.selected_targets = []
        self.last_move = snapshot.last_move
        self.side_elapsed = dict(snapshot.side_elapsed)
        self.side_time_checkpoints = list(
            snapshot.side_time_checkpoints
        )
        self.turn_started_at = None
        self.engine_info = dict(snapshot.engine_info)
        self.side_scores = dict(snapshot.side_scores)
        self.side_terminals = dict(snapshot.side_terminals)
        self.side_resolutions = dict(snapshot.side_resolutions)
        self.search_traces = list(snapshot.search_traces)
        self.current_search_trace = None
        self.search_root_fen = snapshot.search_root_fen
        self.search_side = snapshot.search_side
        self.copy_button_text = "复制诊断"
        self.awaiting_engine = False
        self._active_engine_side = None
        self._engine_search_id = None
        self.status = snapshot.status
        self.effects.reset_history_view()
        self.effects.replay(
            snapshot.redo_steps,
            base_position,
            forward=True,
        )
        if self.game_over:
            self._sync_terminal_callout(self.effects.latest_move_arrival_ms())
        else:
            self.effects.clear_callout()
        self._start_turn_timer()
        self._maybe_start_computer_search()

    def handle_square_click(self, row: int, col: int) -> None:
        side = self.position.side
        if (
            self.game_over
            or self.paused
            or self.awaiting_engine
            or self.side_is_computer[side]
        ):
            return
        if (
            self.effects.blocks_new_selection()
        ):
            self.effects.clear_replay_motion()
        clicked_index = row * BOARD_WIDTH + col
        for move in self.selected_targets:
            if move.to_square == clicked_index:
                self._play_human_move(move)
                return

        piece = self.position.piece_at(clicked_index)
        if piece is not None and piece // PIECES_PER_SIDE == side:
            self.game_timer_started = True
            self._start_turn_timer()
            self.selected = (row, col)
            self.selected_targets = [
                move
                for move in self.legal_moves
                if move.from_square == clicked_index
            ]
        else:
            self.selected = None
            self.selected_targets = []

    def _play_human_move(self, move: Move) -> None:
        self._freeze_turn_timer()
        self.redo_stack.clear()
        before_position = Position.from_fen(self.position.fen())
        captured_piece = self.position.piece_at(move.to_square)
        notation = translate_move(self.position, move.coordinate())
        self.position.push(move)
        self.rule_history.record_move(
            self.position,
            move,
            captured_piece,
        )
        self.history.append(move.coordinate())
        self.history_notation.append(notation)
        self._record_time_checkpoint()
        self.last_move = move
        self.selected = None
        self.selected_targets = []
        self.effects.append_live_move(
            move,
            captured_piece,
            before_position,
        )
        if self._evaluate_after_move():
            return
        self.effects.schedule_sound(
            "capture" if captured_piece is not None else "move",
            self.effects.latest_move_arrival_ms(),
        )
        self.status = ""
        self._start_turn_timer()
        self._maybe_start_computer_search()

    def _side_name(self, side: int) -> str:
        return "红方" if side == RED else "黑方"

    def _rule_status(self, decision: RuleDecision) -> str:
        if decision.reason == NO_LEGAL_MOVES:
            winner = decision.loser ^ 1
            outcome = (
                "被将死"
                if self._decision_is_checkmate(decision)
                else "困毙"
            )
            return "{}{}，{}胜".format(
                self._side_name(decision.loser),
                outcome,
                self._side_name(winner),
            )
        if decision.reason == LONG_CHECK_LOSS:
            return "{}长将，判负".format(self._side_name(decision.loser))
        if decision.reason == LONG_CHASE_LOSS:
            return "{}长捉，判负".format(self._side_name(decision.loser))
        if decision.reason == MUTUAL_CHECK_DRAW:
            return "双方长将，和棋"
        if decision.reason == MUTUAL_LONG_ATTACK_DRAW:
            return "双方长打，和棋"
        if decision.reason == NATURAL_LIMIT_DRAW:
            return "连续六十回合无吃子，和棋"
        if decision.reason == REPETITION_DRAW:
            return "重复局面，和棋"
        return decision.reason

    def _evaluate_after_move(self) -> bool:
        self.legal_moves = self.position.legal_moves()
        if not self.legal_moves:
            decision = RuleDecision(NO_LEGAL_MOVES, self.position.side)
        else:
            decision = judge_simplified_rules(
                self.position,
                self.rule_history,
                GAME_REPETITION_LIMIT,
            )
        if decision is None:
            if self.position.is_in_check(self.position.side):
                self.effects.show_callout(
                    "将军",
                    self.effects.latest_move_arrival_ms(),
                )
            return False
        self.rule_decision = decision
        self.game_over = True
        self.awaiting_engine = False
        self._active_engine_side = None
        self._engine_search_id = None
        self.status = self._rule_status(decision)
        self._sync_terminal_callout(self.effects.latest_move_arrival_ms())
        self.effects.schedule_sound("win", self.effects.latest_move_arrival_ms())
        return True

    def _maybe_start_computer_search(self) -> None:
        while (
            not self.game_over
            and not self.paused
            and not self.awaiting_engine
            and self.side_is_computer[self.position.side]
        ):
            if self._try_opening_book_move():
                continue
            self._start_engine_search()
            return

    def toggle_opening_book(self) -> None:
        if self.opening_book is not None:
            self.opening_book_enabled = not self.opening_book_enabled

    def toggle_variation(self) -> None:
        self.variation_enabled = not self.variation_enabled

    @staticmethod
    def _root_event_from_dict(value: dict) -> RootPerturbationEvent:
        return RootPerturbationEvent(
            ply=int(value["ply"]),
            best_move=str(value["best_move"]),
            selected_move=str(value["selected_move"]),
            search_score=int(value["search_score"]),
            anchor_score=int(value["anchor_score"]),
            selected_score=int(value["selected_score"]),
            score_gap_cp=int(value["score_gap_cp"]),
            roll=float(value["roll"]),
            candidate_depth=int(value["candidate_depth"]),
            candidate_limit=int(value["candidate_limit"]),
            margin_cp=int(value["margin_cp"]),
            candidate_source=str(value["candidate_source"]),
            candidates=tuple(
                (
                    str(item["move"]),
                    int(item["score"]),
                    int(item["score_gap_cp"]),
                )
                for item in value.get("candidates", ())
            ),
        )

    def _try_opening_book_move(self) -> bool:
        if not self.opening_book_enabled or self.opening_book is None:
            return False
        choice = self.opening_book.choose(
            self.history,
            self.legal_moves,
            self._opening_book_rng,
        )
        if choice is None:
            return False
        self._opening_book_used = True
        self._play_opening_book_move(choice)
        return True

    def _play_opening_book_move(self, choice: PlayBookChoice) -> None:
        move = choice.move
        coordinate = move.coordinate()
        self._freeze_turn_timer()
        before_position = Position.from_fen(self.position.fen())
        captured_piece = self.position.piece_at(move.to_square)
        notation = translate_move(self.position, coordinate)
        self.redo_stack.clear()
        self.position.push(move)
        self.rule_history.record_move(
            self.position,
            move,
            captured_piece,
        )
        self.history.append(coordinate)
        self.history_notation.append(notation)
        self._record_time_checkpoint()
        self.last_move = move
        self.selected = None
        self.selected_targets = []
        self.effects.append_live_move(
            move,
            captured_piece,
            before_position,
        )
        if self._evaluate_after_move():
            return
        self.effects.schedule_sound(
            "capture" if captured_piece is not None else "move",
            self.effects.latest_move_arrival_ms(),
        )
        self.status = "开局库：{} · {}/{}".format(
            notation.text,
            choice.weight,
            choice.total_weight,
        )
        self._start_turn_timer()

    def _start_engine_search(self) -> None:
        if self.paused or self.game_over:
            return
        side = self.position.side
        mode = self.side_evaluator[side]
        if mode == "nnue" and self.nnue_model is None:
            self.status = "切换评估失败：缺少网络模型"
            return
        if self._variation_window_start is None:
            start = (
                len(self.history) + 1
                if self._opening_book_used
                else 1
            )
            self._variation_window_start = start
            self._variation_window_end = (
                start + ROOT_PERTURBATION_WINDOW_PLIES - 1
            )
        engine = self._engine_for(side)
        set_threads = getattr(engine, "set_threads", None)
        if set_threads is not None:
            try:
                set_threads(self.search_threads[side])
            except Exception as exc:
                self.status = "切换线程数失败：{}".format(exc)
                return
        if self._applied_evaluator.get(side) != mode:
            model = self.nnue_model if mode == "nnue" else None
            try:
                engine.set_evaluator(model)
            except Exception as exc:
                self.status = "切换评估失败：{}".format(exc)
                return
            self._applied_evaluator[side] = mode

        trace = SearchTrace(
            self.history,
            self.position.fen(),
            side,
            self.search_depths[side],
            self.time_limit,
        )
        self.awaiting_engine = True
        self.status = ""
        self.engine_info = {}
        self.side_scores[side] = None
        self.side_terminals[side] = None
        self.side_resolutions[side] = None
        self.game_timer_started = True
        self._start_clock()
        self.search_root_fen = self.position.fen()
        self.search_side = side
        self.current_search_trace = trace
        self._active_engine_side = side
        self._engine_search_id = None
        ply = len(self.history) + 1
        if (
            self.variation_enabled
            and self._variation_window_end is not None
            and self._variation_window_start <= ply <= self._variation_window_end
            and len(self.legal_moves) > 1
        ):
            config = self.variation_config._replace(
                enabled=True,
                seed=self.variation_seed,
                start_ply=self._variation_window_start,
                end_ply=self._variation_window_end,
            )
            request = getattr(engine, "request_root_candidates", None)
            if request is not None:
                try:
                    engine.set_position(self.history)
                    request(
                        config.seed,
                        config.score_margin_cp,
                        config.candidate_limit,
                        config.start_ply,
                        config.end_ply,
                        True,
                    )
                except (AttributeError, RuntimeError):
                    pass
                else:
                    self.awaiting_engine = False
                    self._pending_variation_move = None
                    self._pending_variation_event = None
                    self._pending_variation_side = side
                    return
        selected_depth = self.search_depths[side]
        effective_depth = (
            selected_depth if selected_depth > 0 else MAX_SEARCH_DEPTH
        )
        time_limit = self.time_limit if self.time_limit > 0 else None
        self._engine_search_id = engine.start_search(
            self.history,
            depth=effective_depth,
            time_limit=time_limit,
            mate_policy=MATE_POLICY_FIRST,
        )

    def process_engine_events(self) -> None:
        seen = set()
        pending = []
        for engine in tuple(self.engines.values()):
            if id(engine) in seen:
                continue
            seen.add(id(engine))
            for event in engine.poll_events():
                pending.append((engine, event))

        for engine, event in pending:
            if event.kind in ("rootcandidate", "rootcandidates"):
                if (
                    self._pending_variation_side is None
                    or engine is not self.engines.get(
                        self._pending_variation_side
                    )
                ):
                    continue
                if event.kind == "rootcandidate":
                    try:
                        payload = json.loads(
                            event.line.split(" ", 1)[1]
                        )
                        variation = self._root_event_from_dict(payload)
                        self._pending_variation_event = variation
                        if self._pending_variation_move is None:
                            self.engine_info = {
                                "depth": variation.candidate_depth,
                                "score": variation.anchor_score,
                            }
                            side = self._pending_variation_side
                            if side is not None:
                                self.side_scores[side] = variation.anchor_score
                                self.side_terminals[side] = None
                                self.side_resolutions[side] = None
                    except (
                        OSError,
                        ValueError,
                        TypeError,
                        KeyError,
                        json.JSONDecodeError,
                    ):
                        self._pending_variation_event = None
                else:
                    self._finish_root_candidates()
                continue
            if not self.awaiting_engine:
                continue
            active = self.engines.get(self._active_engine_side)
            if engine is not active:
                continue
            if (
                event.search_id is not None
                and event.search_id != self._engine_search_id
            ):
                continue
            if event.kind == "info":
                if self.current_search_trace is not None:
                    self.current_search_trace.info_lines.append(event.line)
                info = _engine_info_from_search_line(
                    event.line,
                    self.search_root_fen,
                )
                self.engine_info = info
                score = info.get("score")
                if score is not None and self._active_engine_side is not None:
                    self.side_scores[self._active_engine_side] = int(score)
                    terminal = info.get("terminal")
                    self.side_terminals[self._active_engine_side] = (
                        str(terminal) if terminal is not None else None
                    )
                    resolution = info.get("resolution")
                    self.side_resolutions[self._active_engine_side] = (
                        str(resolution) if resolution is not None else None
                    )
            elif event.kind == "error":
                self.status = event.line.replace("info string error: ", "")
            elif event.kind == "bestmove":
                self._apply_engine_bestmove(event)

    def _finish_current_search(self, event: EngineEvent) -> None:
        if self.current_search_trace is None:
            return
        parts = event.line.split()
        best_move = parts[1] if len(parts) >= 2 else "none"
        self.current_search_trace.finish(best_move)
        self.search_traces.append(self.current_search_trace)
        self.current_search_trace = None

    def _apply_engine_bestmove(self, event: EngineEvent) -> None:
        if not self.awaiting_engine:
            return
        if (
            event.search_id is not None
            and event.search_id != self._engine_search_id
        ):
            return
        self._finish_current_search(event)
        parts = event.line.split()
        if len(parts) < 2 or parts[1] in ("none", "nobestmove"):
            if self.legal_moves:
                self.awaiting_engine = False
                self._active_engine_side = None
                self._engine_search_id = None
                self.status = "引擎返回了无效的空着法"
                return
            self._freeze_turn_timer()
            self.rule_decision = RuleDecision(
                NO_LEGAL_MOVES,
                self.position.side,
            )
            self.game_over = True
            self.awaiting_engine = False
            self._active_engine_side = None
            self._engine_search_id = None
            self.status = self._rule_status(self.rule_decision)
            self._sync_terminal_callout()
            self.effects.play_sound("win")
            return

        coordinate = parts[1]
        move = next(
            (move for move in self.legal_moves if move.coordinate() == coordinate),
            None,
        )
        if move is None:
            self.awaiting_engine = False
            self._active_engine_side = None
            self._engine_search_id = None
            self.status = "引擎返回了非法着法：{}".format(coordinate)
            return

        score = self.engine_info.get("score")
        completed_depth = self.engine_info.get("depth")
        if (
            self.variation_enabled
            and score is not None
            and completed_depth is not None
            and self._variation_window_start is not None
            and self._variation_window_end is not None
        ):
            config = self.variation_config._replace(
                enabled=True,
                seed=self.variation_seed,
                start_ply=self._variation_window_start,
                end_ply=self._variation_window_end,
            )
            if should_trigger(
                config,
                self.variation_seed,
                self.position,
                self.rule_history,
                move,
                int(score),
                int(completed_depth),
            ):
                side = self._active_engine_side
                engine = self.engines.get(side) if side is not None else None
                request = getattr(engine, "request_root_candidates", None)
                if request is not None:
                    try:
                        request(
                            self.variation_seed,
                            config.score_margin_cp,
                            config.candidate_limit,
                            config.start_ply,
                            config.end_ply,
                        )
                    except (AttributeError, RuntimeError):
                        pass
                    else:
                        self._pending_variation_move = move
                        self._pending_variation_event = None
                        self._pending_variation_side = side
                        self.awaiting_engine = False
                        self._active_engine_side = None
                        self._engine_search_id = None
                        return

        self._commit_engine_move(move, coordinate)

    def _finish_root_candidates(self) -> None:
        move = self._pending_variation_move
        direct = move is None
        event = self._pending_variation_event
        self._pending_variation_move = None
        self._pending_variation_event = None
        self._pending_variation_side = None
        if event is not None:
            selected = next(
                (
                    candidate
                    for candidate in self.legal_moves
                    if candidate.coordinate() == event.selected_move
                ),
                None,
            )
            if selected is not None:
                move = selected
                self.variation_events.append(event)
        if move is None:
            self.awaiting_engine = False
            self._active_engine_side = None
            self._engine_search_id = None
            self.status = "引擎返回了非法着法：none"
            return
        if self.current_search_trace is not None:
            if direct and event is not None:
                self.current_search_trace.max_depth = event.candidate_depth
            self.current_search_trace.finish(move.coordinate())
            self.search_traces.append(self.current_search_trace)
            self.current_search_trace = None
        self._commit_engine_move(move, move.coordinate())

    def _commit_engine_move(self, move: Move, coordinate: str) -> None:
        self.redo_stack.clear()
        self._freeze_turn_timer()
        before_position = Position.from_fen(self.position.fen())
        captured_piece = self.position.piece_at(move.to_square)
        notation = translate_move(self.position, coordinate)
        self.position.push(move)
        self.rule_history.record_move(
            self.position,
            move,
            captured_piece,
        )
        self.history.append(coordinate)
        self.history_notation.append(notation)
        self._record_time_checkpoint()
        self.last_move = move
        self.awaiting_engine = False
        self._active_engine_side = None
        self._engine_search_id = None
        self.effects.append_live_move(
            move,
            captured_piece,
            before_position,
        )
        if self._evaluate_after_move():
            return
        self.effects.schedule_sound(
            "capture" if captured_piece is not None else "move",
            self.effects.latest_move_arrival_ms(),
        )
        self.status = ""
        self._start_turn_timer()
        self._maybe_start_computer_search()

    def set_side_controller(self, side: int, is_computer: bool) -> None:
        if self.side_is_computer[side] == is_computer:
            return
        restart_needed = self._active_engine_side == side
        if restart_needed:
            self._cancel_current_search()
        self.side_is_computer[side] = is_computer
        self.side_scores[side] = None
        self.side_terminals[side] = None
        self.side_resolutions[side] = None
        if self.position.side == side:
            if is_computer:
                self.turn_started_at = None
            else:
                self._start_turn_timer()
            self.selected = None
            self.selected_targets = []
        if not self.game_over:
            self.status = ""
        if is_computer:
            self._maybe_start_computer_search()

    def _set_side_evaluator(self, side: int, mode: str) -> None:
        if mode not in ("baseline", "nnue"):
            return
        if self.side_evaluator[side] == mode:
            return
        if not self.side_is_computer[side]:
            return
        if self.paused and self.awaiting_engine:
            return
        model_path = self.nnue_model if mode == "nnue" else None
        if mode == "nnue" and (
            model_path is None or not model_path.is_file()
        ):
            model_path = _choose_nnue_model()
            if model_path is None:
                return
        old_mode = self.side_evaluator[side]
        restart_search = self._active_engine_side == side
        self.side_evaluator[side] = mode
        try:
            engine = self._engine_for(side)
            if self._applied_evaluator.get(side) != mode:
                if restart_search:
                    self._cancel_current_search()
                engine.set_evaluator(model_path)
                self._applied_evaluator[side] = mode
                for other_side, other_engine in self.engines.items():
                    if other_engine is engine:
                        self._applied_evaluator[other_side] = mode
        except Exception as exc:
            self.side_evaluator[side] = old_mode
            self.status = "切换评估失败：{}".format(exc)
            return
        self.nnue_model = model_path if mode == "nnue" else self.nnue_model
        self.side_scores[side] = None
        self.side_terminals[side] = None
        self.side_resolutions[side] = None
        if restart_search:
            self._cancel_current_search()
            self._maybe_start_computer_search()
        elif not self.game_over:
            self.status = ""

    def toggle_board(self) -> None:
        self.board_flipped = not self.board_flipped
        self.selected = None
        self.selected_targets = []




    def diagnostic_report(self) -> str:
        return build_diagnostic_report(
            self.position,
            self.history,
            self.history_notation,
            self.search_depths[RED],
            self.search_depths[BLACK],
            self.time_limit,
            self.search_traces,
            self.current_search_trace,
            rule_set=self.rule_set,
            rule_reason=(
                self.rule_decision.reason
                if self.rule_decision is not None
                else None
            ),
            rule_loser=(
                self.rule_decision.loser
                if self.rule_decision is not None
                else None
            ),
        )

    def copy_diagnostics(self) -> str:
        report = self.diagnostic_report()
        self.copy_button_text = (
            "已复制" if self.effects.copy_to_clipboard(report) else "复制失败"
        )
        return report

    def _select_seat_mode(self, side: int, mode: str) -> None:
        if mode == "human":
            self.set_side_controller(side, False)
            return
        self.set_side_controller(side, True)
        self._set_side_evaluator(side, mode)

    def set_side_depth(self, side: int, value: int) -> None:
        value = min(
            MAX_SEARCH_DEPTH,
            max(MIN_SEARCH_DEPTH, value),
        )
        if value == 0 and self.time_limit == 0:
            return
        self.search_depths[side] = value

    def set_side_threads(self, side: int, value: int) -> None:
        self.search_threads[side] = max(MIN_SEARCH_THREADS, value)

