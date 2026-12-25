from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import pygame

from .diagnostics import SearchTrace, build_diagnostic_report
from .engine_client import EngineClient, EngineEvent
from .layout import BLACK, BOARD_HEIGHT, BOARD_WIDTH, PIECES_PER_SIDE, RED
from .notation import ChineseMove, translate_move, translate_move_sequence
from .openings import Opening, load_single_opening
from .play_book import DEFAULT_PLAY_BOOK_PATH, PlayBook, PlayBookChoice
from .position import Move, Position, START_FEN
from .root_perturbation import (
    BOOK_EXIT_ROOT_PERTURBATION_PLIES,
    DEFAULT_ROOT_PERTURBATION_END_PLY,
    DEFAULT_ROOT_PERTURBATION_START_PLY,
    RootPerturbationConfig,
    RootPerturbationEvent,
    should_trigger,
)
from .rules import (
    GAME_REPETITION_LIMIT,
    LONG_CHECK_LOSS,
    MUTUAL_CHECK_DRAW,
    NATURAL_LIMIT_DRAW,
    NO_LEGAL_MOVES,
    REPETITION_DRAW,
    RULESET_SIMPLIFIED,
    RuleDecision,
    RuleHistory,
    judge_simplified_rules,
)
from .search import MATE_POLICY_FIRST, MATE_SCORE, mate_distance
from .layout import iter_bits
from .sound import SoundBank
from .sound_wood import SoundBank as WoodSoundBank
from .ui.drawing import (
    Drawing,
    dpi_scale,
    enable_dpi_awareness,
    window_dpi,
)
from .ui.board import (
    BOARD_LEFT as BOARD_GRID_LEFT,
    BOARD_TOP as BOARD_GRID_TOP,
    _MoveStep,
    BoardPicture,
    BoardView,
)
from .ui.info_panel import InfoPanel, InfoPanelState
from .ui.debug_panel import DebugPanel, DebugPanelState
from .match_session import MatchSession

_DEFAULT_OPENING_BOOK = object()

CELL_SIZE = 60
BOARD_LEFT = 55
BOARD_TOP = 55
BOARD_RIGHT = BOARD_LEFT + (BOARD_WIDTH - 1) * CELL_SIZE
BOARD_BOTTOM = BOARD_TOP + (BOARD_HEIGHT - 1) * CELL_SIZE
BOARD_FRAME_MARGIN = 34
PANEL_MARGIN = 20
PANEL_GAP = 16
PANEL_LEFT = (
    BOARD_RIGHT + BOARD_FRAME_MARGIN + PANEL_GAP + PANEL_MARGIN
)
INFO_PANEL_WIDTH = 480
DEBUG_PANEL_WIDTH = 400
PANEL_RIGHT = PANEL_LEFT + INFO_PANEL_WIDTH
DEBUG_PANEL_LEFT = PANEL_RIGHT + PANEL_GAP + PANEL_MARGIN
DEBUG_PANEL_RIGHT = DEBUG_PANEL_LEFT + DEBUG_PANEL_WIDTH
WINDOW_WIDTH = DEBUG_PANEL_RIGHT + 30
WINDOW_HEIGHT = 720
BOARD_VIEW_HEIGHT = 676
PANEL_TOP = 21
PANEL_BOTTOM = PANEL_TOP + BOARD_VIEW_HEIGHT
CONTROL_RIGHT = PANEL_RIGHT - 16
CONTROL_TOP = 53
CONTROL_HEIGHT = 34
HEADER_CENTER = CONTROL_TOP + CONTROL_HEIGHT // 2
TOGGLE_SEGMENT_WIDTH = 42
TOGGLE_SEGMENT_GAP = 2
DEPTH_BUTTON_WIDTH = 30
DEPTH_VALUE_WIDTH = 58
DEPTH_CONTROL_GAP = 6
PIECE_RADIUS = 25
PIECE_SUPERSAMPLE = 4
PIECE_SPRITE_PADDING = 4
SELECTED_PIECE_SCALE = 1.22
DEFAULT_SEARCH_DEPTH = 8
DEFAULT_TIME_LIMIT = 0
MIN_SEARCH_DEPTH = 0
MAX_SEARCH_DEPTH = 64
MIN_TIME_LIMIT = 0
MAX_TIME_LIMIT = 60
TIME_LIMIT_STEP = 1
SEAT_TOP = 104
SEAT_HEIGHT = 110
SEAT_GAP = 8
SEAT_BUTTON_HEIGHT = 27
SEAT_EVALUATION_TOP = 76
HISTORY_ROW_HEIGHT = 22
HISTORY_MAX_VISIBLE_ROWS = 9
INFO_DIVIDER_Y = 323
INFO_HISTORY_TOP = 332
INFO_ANALYSIS_TOP = SEAT_TOP + SEAT_HEIGHT + 14
INFO_FOOTER_BOTTOM_MARGIN = 60
INFO_HISTORY_FOOTER_GAP = 5
CALLOUT_FADE_IN_MS = 130
CALLOUT_CHECK_FADE_OUT_MS = 400
CAPTURE_EFFECT_DURATION_MS = 340
MOVE_ANIMATION_MS = 150
LANDING_EFFECT_DURATION_MS = 140
ATTENTION_TREMOR_MS = 160
ATTENTION_FADE_OUT_MS = 150
ATTENTION_CONTRACT_MS = 180
ATTENTION_CONTRACT_SCALE = 1.24
ATTENTION_MARKER_SIZE = 80
ATTENTION_MARKER_SUPERSAMPLE = 4
DEBUG_ITERATION_ROWS = 12
DEBUG_TABLE_TOP = 202
DEBUG_ROW_HEIGHT = 26
DEBUG_NUMBER_FONT_SIZE = 15
DEBUG_CONTROL_NUMBER_FONT_SIZE = 24
DEPTH_NUMBER_FONT_SIZE = 18
TIME_VALUE_WIDTH = 42
DEBUG_SUMMARY_SEPARATOR_Y = 558
DEBUG_SUMMARY_LABEL_Y = 570
DEBUG_SUMMARY_TEXT_Y = 594
MAIN_VARIATION_MAX_MOVES = 12

RED_PIECE_TEXT = ("帅", "仕", "相", "马", "车", "炮", "兵")
BLACK_PIECE_TEXT = ("将", "士", "象", "马", "车", "炮", "卒")

BACKGROUND = (28, 32, 40)
WOOD = (226, 197, 139)
WOOD_DARK = (105, 73, 43)
PANEL = (216, 210, 200)
PANEL_ELEVATED = (232, 226, 215)
PANEL_BORDER = (179, 173, 164)
SEAT_IDLE = (222, 217, 208)
TEXT = (37, 38, 42)
MUTED = (92, 88, 82)
RED_COLOR = (184, 45, 43)
BLACK_COLOR = (37, 38, 42)
PANEL_RED_TEXT = (159, 48, 47)
HINT_GREEN = (76, 133, 89)
HINT_RED = (206, 40, 44)
HINT_DOT_RADIUS = 6
HINT_DOT_ALPHA = 204
HALO_WHITE = (255, 248, 232)
SCORE_RED_TEXT = PANEL_RED_TEXT
SCORE_BLACK_TEXT = TEXT
APP_ICON_PATH = Path(__file__).resolve().parent.parent / "assets" / "app-icon.png"
BRUSH_FONT_PATH = (
    Path(__file__).resolve().parent.parent
    / "assets"
    / "fonts"
    / "MaShanZheng"
    / "MaShanZheng-Regular.ttf"
)
DEFAULT_OPENINGS_DIR = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "openings"
    / "wxf_real"
)
DEFAULT_MODELS_DIR = (
    Path(__file__).resolve().parent.parent
    / "local"
    / "models"
)
DEFAULT_NNUE_MODEL = DEFAULT_MODELS_DIR / "current.npz"
BOARD_VIEW_LEFT = 21
BOARD_VIEW_TOP = 21
INFO_PANEL_VIEW_LEFT = PANEL_LEFT - 20
INFO_PANEL_VIEW_TOP = PANEL_TOP
DEBUG_PANEL_VIEW_LEFT = DEBUG_PANEL_LEFT - 20
DEBUG_PANEL_VIEW_TOP = PANEL_TOP


def _square_center(
    row: int,
    col: int,
    flipped: bool = False,
) -> Tuple[int, int]:
    display_row = row if flipped else BOARD_HEIGHT - 1 - row
    display_col = BOARD_WIDTH - 1 - col if flipped else col
    return (
        BOARD_VIEW_LEFT + BOARD_GRID_LEFT + display_col * CELL_SIZE,
        BOARD_VIEW_TOP + BOARD_GRID_TOP + display_row * CELL_SIZE,
    )


def _screen_to_square(
    x: int,
    y: int,
    flipped: bool = False,
) -> Optional[Tuple[int, int]]:
    local_x = x - BOARD_VIEW_LEFT
    local_y = y - BOARD_VIEW_TOP
    col_float = (local_x - BOARD_GRID_LEFT) / CELL_SIZE
    screen_row_float = (local_y - BOARD_GRID_TOP) / CELL_SIZE
    col = round(col_float)
    screen_row = round(screen_row_float)
    if not (0 <= col < BOARD_WIDTH and 0 <= screen_row < BOARD_HEIGHT):
        return None
    if abs(local_x - (BOARD_GRID_LEFT + col * CELL_SIZE)) > CELL_SIZE * 0.42:
        return None
    if abs(local_y - (BOARD_GRID_TOP + screen_row * CELL_SIZE)) > CELL_SIZE * 0.42:
        return None
    if flipped:
        return screen_row, BOARD_WIDTH - 1 - col
    return BOARD_HEIGHT - 1 - screen_row, col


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


def _copy_to_clipboard(text: str) -> bool:
    root = None
    try:
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        root.clipboard_clear()
        root.clipboard_append(text)
        root.update()
        return True
    except Exception:
        return False
    finally:
        if root is not None:
            root.destroy()


def _choose_game_file() -> Optional[Path]:
    root = None
    try:
        import tkinter
        from tkinter import filedialog

        root = tkinter.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        initial_directory = (
            DEFAULT_OPENINGS_DIR
            if DEFAULT_OPENINGS_DIR.is_dir()
            else APP_ICON_PATH.parent.parent
        )
        selected = filedialog.askopenfilename(
            parent=root,
            title="载入对局",
            initialdir=str(initial_directory),
            filetypes=(
                ("对局 JSON", "*.json"),
                ("所有文件", "*.*"),
            ),
        )
        return Path(selected) if selected else None
    except Exception:
        return None
    finally:
        if root is not None:
            root.destroy()


def _choose_nnue_model() -> Optional[Path]:
    root = None
    try:
        import tkinter
        from tkinter import filedialog

        root = tkinter.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        initial_directory = (
            DEFAULT_MODELS_DIR
            if DEFAULT_MODELS_DIR.is_dir()
            else APP_ICON_PATH.parent.parent
        )
        selected = filedialog.askopenfilename(
            parent=root,
            title="选择 NNUE 模型",
            initialdir=str(initial_directory),
            filetypes=(
                ("NNUE 模型", "*.npz"),
                ("所有文件", "*.*"),
            ),
        )
        return Path(selected).resolve() if selected else None
    except Exception:
        return None
    finally:
        if root is not None:
            root.destroy()


class _GameSnapshot(NamedTuple):
    position_fen: str
    history: Tuple[str, ...]
    notation: Tuple[ChineseMove, ...]
    last_move: Optional[Move]
    engine_info: Dict[str, object]
    side_scores: Dict[int, Optional[int]]
    search_root_fen: str
    search_side: int
    search_traces: Tuple[SearchTrace, ...]
    status: str
    awaiting_engine: bool
    rule_decision: Optional[RuleDecision]
    game_over: bool
    side_elapsed: Dict[int, float]
    side_time_checkpoints: Tuple[Tuple[float, float], ...]
    redo_steps: Tuple["_MoveStep", ...]
    variation_events: Tuple[RootPerturbationEvent, ...] = ()


class ChessApp:
    def __init__(
        self,
        engine: Optional[EngineClient] = None,
        show_window: bool = True,
        sound: Optional[SoundBank] = None,
        sound_style: str = "classic",
        nnue_model: Optional[Path] = None,
        opening_book_path: object = _DEFAULT_OPENING_BOOK,
        opening_book: Optional[PlayBook] = None,
    ) -> None:
        enable_dpi_awareness()
        pygame.init()
        if APP_ICON_PATH.exists():
            pygame.display.set_icon(pygame.image.load(str(APP_ICON_PATH)))
        pygame.display.set_caption("中国象棋")
        flags = 0 if show_window else pygame.HIDDEN
        self._show_window = show_window
        self._window_flags = flags
        self.ui_scale = dpi_scale(window_dpi()) if show_window else 1.0
        self.drawing = Drawing(self.ui_scale)
        self.info_panel = InfoPanel(self.drawing)
        self.debug_panel = DebugPanel(self.drawing)
        self.screen = pygame.display.set_mode(
            self._size_px((WINDOW_WIDTH, WINDOW_HEIGHT)),
            flags,
        )
        self._window_handle = 0
        try:
            self._window_handle = int(
                pygame.display.get_wm_info().get("window", 0)
            )
        except (AttributeError, pygame.error):
            pass
        self.clock = pygame.time.Clock()
        self.board = BoardView(self.drawing)
        self._build_render_resources()
        self.sound_styles = {
            "classic": sound if sound is not None else SoundBank(),
            "wood": sound if sound is not None else WoodSoundBank(),
        }
        self.sound_style = sound_style if sound_style in self.sound_styles else "classic"
        self.sound = self.sound_styles[self.sound_style]
        self.running = True
        requested_book = (
            DEFAULT_PLAY_BOOK_PATH
            if opening_book_path is _DEFAULT_OPENING_BOOK
            else opening_book_path
        )
        self.session = MatchSession(
            self,
            engine=engine,
            nnue_model=nnue_model,
            opening_book_path=requested_book,
            opening_book=opening_book,
        )

    def __getattr__(self, name: str) -> object:
        session = self.__dict__.get("session")
        if session is not None and hasattr(session, name):
            return getattr(session, name)
        raise AttributeError(name)

    def __setattr__(self, name: str, value: object) -> None:
        session = self.__dict__.get("session")
        if session is not None and hasattr(session, name):
            setattr(session, name, value)
            return
        object.__setattr__(self, name, value)

    def reset_history_view(self) -> None:
        self.info_panel.reset_history_view()

    def show_callout(
        self,
        text: str,
        started_ms: Optional[int] = None,
    ) -> None:
        self.board.show_callout(
            text,
            pygame.time.get_ticks() if started_ms is None else started_ms,
        )

    def clear_callout(self) -> None:
        self.board.clear_callout()

    def clear_capture_effects(self) -> None:
        self.board._clear_capture_effects()

    def clear_landing_effects(self) -> None:
        self.board._clear_landing_effects()

    def clear_scheduled_sounds(self) -> None:
        self.board._clear_scheduled_sounds()

    def clear_replay_motion(self) -> None:
        self.board.clear_replay_motion()

    def clear_attention_marks(self) -> None:
        self.board.clear_attention()

    def schedule_sound(self, kind: str, play_at_ms: int) -> None:
        self.board.schedule_sound(kind, play_at_ms)

    def replay(
        self,
        steps: Sequence[object],
        base_position: Position,
        forward: bool,
    ) -> None:
        self.board.replay(
            steps,
            base_position,
            forward,
            pygame.time.get_ticks(),
            self.game_over,
        )

    def append_live_move(
        self,
        move: Move,
        captured_piece: Optional[int],
        before_position: Position,
    ) -> None:
        self.board.append_live_move(
            move,
            captured_piece,
            before_position,
            pygame.time.get_ticks(),
        )

    def latest_move_arrival_ms(self) -> int:
        return self.board.latest_move_arrival_ms(pygame.time.get_ticks())

    def blocks_new_selection(self) -> bool:
        motion = self.board.replay_motion
        return motion is not None and not motion.appendable

    def play_sound(self, kind: str) -> None:
        self.sound.play(kind)

    def choose_game_file(self) -> Optional[Path]:
        return _choose_game_file()

    def copy_to_clipboard(self, text: str) -> bool:
        return _copy_to_clipboard(text)

    def _set_sound_style(self, style: str) -> None:
        if style not in self.sound_styles:
            return
        self.sound_style = style
        self.sound = self.sound_styles[style]
        self.sound.play("move")

    def _build_render_resources(self) -> None:
        self.title_font = self.drawing.font(26, bold=True)
        self.body_font = self.drawing.font(20)
        self.small_font = self.drawing.font(16)
        self.number_font = self.drawing.tabular_font(DEBUG_NUMBER_FONT_SIZE)
        self.control_number_font = self.drawing.tabular_font(
            DEBUG_CONTROL_NUMBER_FONT_SIZE
        )
        self.depth_number_font = self.drawing.tabular_font(
            DEPTH_NUMBER_FONT_SIZE
        )
        self.evaluation_text_font = self.drawing.font(18, bold=True)

    def _refresh_ui_scale(self) -> None:
        if not self._show_window or sys.platform != "win32":
            return
        new_scale = dpi_scale(window_dpi(self._window_handle))
        if abs(new_scale - self.ui_scale) < 0.001:
            return
        self.ui_scale = new_scale
        self.drawing = Drawing(new_scale)
        self.board.update_drawing(self.drawing)
        self.info_panel.update_drawing(self.drawing)
        self.debug_panel.update_drawing(self.drawing)
        self.screen = pygame.display.set_mode(
            self._size_px((WINDOW_WIDTH, WINDOW_HEIGHT)),
            self._window_flags,
        )
        self._build_render_resources()

    def _px(self, value: float) -> int:
        return self.drawing.px(value)

    def _point_px(self, point: Sequence[float]) -> Tuple[int, int]:
        return self.drawing.point_px(point)

    def _size_px(self, size: Sequence[float]) -> Tuple[int, int]:
        return self.drawing.size_px(size)

    def _rect_px(self, rect: pygame.Rect) -> pygame.Rect:
        return self.drawing.rect_px(rect)

    def _point_logical(self, point: Sequence[float]) -> Tuple[int, int]:
        return self.drawing.point_logical(point)

    def _new_surface(
        self,
        size: Sequence[float],
        flags: int = 0,
    ) -> pygame.Surface:
        return self.drawing.new_surface(size, flags)

    @staticmethod
    def _native_surface(source: object) -> pygame.Surface:
        return Drawing.native_surface(source)

    def _blit(
        self,
        surface: pygame.Surface,
        source: object,
        destination: object,
    ) -> None:
        self.drawing.blit(surface, source, destination)

    def _blit_centered(
        self,
        surface: pygame.Surface,
        source: object,
        center: Sequence[float],
    ) -> None:
        self.drawing.blit_centered(surface, source, center)

    def _draw_rect(
        self,
        surface: pygame.Surface,
        color: object,
        rect: object,
        width: int = 0,
        border_radius: int = 0,
    ) -> None:
        self.drawing.rect(surface, color, rect, width, border_radius)

    def _draw_line(
        self,
        surface: pygame.Surface,
        color: object,
        start: Sequence[float],
        end: Sequence[float],
        width: int = 1,
    ) -> None:
        self.drawing.line(surface, color, start, end, width)

    def _draw_circle(
        self,
        surface: pygame.Surface,
        color: object,
        center: Sequence[float],
        radius: float,
        width: int = 0,
    ) -> None:
        self.drawing.circle(surface, color, center, radius, width)

    def _draw_polygon(
        self,
        surface: pygame.Surface,
        color: object,
        points: Sequence[Sequence[float]],
    ) -> None:
        self.drawing.polygon(surface, color, points)

    def _draw_ellipse(
        self,
        surface: pygame.Surface,
        color: object,
        rect: object,
        width: int = 0,
    ) -> None:
        self.drawing.ellipse(surface, color, rect, width)

    def _apply_info_command(self, command: Tuple[str, ...]) -> bool:
        name = command[0]
        if name == "undo":
            self.undo_move()
        elif name == "redo":
            self.redo_move()
        elif name == "reset":
            self.reset_game()
        elif name == "load":
            self.load_game_file()
        elif name == "pause":
            self.toggle_pause()
        elif name == "flip":
            self.toggle_board()
        elif name == "opening_book":
            self.toggle_opening_book()
        elif name == "variation":
            self.toggle_variation()
        elif name == "latest":
            self.info_panel.show_latest()
        elif name == "seat_mode":
            self._select_seat_mode(int(command[1]), command[2])
        elif name == "depth":
            self._adjust_side_depth(int(command[1]), int(command[2]))
        elif name == "sound":
            self._set_sound_style(command[1])
        else:
            return False
        return True

    def _apply_debug_command(self, command: str) -> bool:
        if command == "copy_diagnostics":
            self.copy_diagnostics()
        elif command == "time_minus":
            value = max(
                MIN_TIME_LIMIT,
                self.time_limit - TIME_LIMIT_STEP,
            )
            if value > 0 or all(
                depth > 0 for depth in self.search_depths.values()
            ):
                self.time_limit = value
                self.copy_button_text = "复制诊断"
        elif command == "time_plus":
            self.time_limit = min(
                MAX_TIME_LIMIT,
                self.time_limit + TIME_LIMIT_STEP,
            )
            self.copy_button_text = "复制诊断"
        else:
            return False
        return True

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type in (
            pygame.WINDOWDISPLAYCHANGED,
            pygame.WINDOWMOVED,
        ):
            self._refresh_ui_scale()
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.running = False
            elif event.key == pygame.K_r:
                self.reset_game()
            elif event.key == pygame.K_z and event.mod & pygame.KMOD_CTRL:
                if event.mod & pygame.KMOD_SHIFT:
                    self.redo_move()
                else:
                    self.undo_move()
            elif event.key == pygame.K_y and event.mod & pygame.KMOD_CTRL:
                self.redo_move()
            elif event.key == pygame.K_o and event.mod & pygame.KMOD_CTRL:
                self.load_game_file()
            elif event.key == pygame.K_SPACE:
                self.toggle_pause()
            elif event.key == pygame.K_PAGEUP:
                self.info_panel.scroll_history(-1)
            elif event.key == pygame.K_PAGEDOWN:
                self.info_panel.scroll_history(1)
            elif event.key == pygame.K_HOME:
                self.info_panel.scroll_to_start()
            elif event.key == pygame.K_END:
                self.info_panel.show_latest()
        elif event.type == pygame.MOUSEWHEEL:
            mouse_position = self._point_logical(pygame.mouse.get_pos())
            if (
                self.info_panel.history_viewport.move(
                    INFO_PANEL_VIEW_LEFT,
                    INFO_PANEL_VIEW_TOP,
                ).collidepoint(mouse_position)
                and self.info_panel.history_can_scroll()
            ):
                self.info_panel.scroll_history(-1 if event.y > 0 else 1)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            event.pos = self._point_logical(event.pos)
            self.info_panel.present(self._info_panel_state())
            command = self.info_panel.command_at(
                (
                    event.pos[0] - INFO_PANEL_VIEW_LEFT,
                    event.pos[1] - INFO_PANEL_VIEW_TOP,
                )
            )
            if command is not None and self._apply_info_command(command):
                return
            self.debug_panel.present(self._debug_panel_state())
            command = self.debug_panel.command_at(
                (
                    event.pos[0] - DEBUG_PANEL_VIEW_LEFT,
                    event.pos[1] - DEBUG_PANEL_VIEW_TOP,
                )
            )
            if command is not None and self._apply_debug_command(command):
                return
            square = _screen_to_square(*event.pos, flipped=self.board_flipped)
            if square is not None:
                self.handle_square_click(*square)

    def _info_panel_state(self) -> InfoPanelState:
        return InfoPanelState(
            position=self.position,
            awaiting_engine=self.awaiting_engine,
            board_flipped=self.board_flipped,
            engine_info=self.engine_info,
            game_over=self.game_over,
            history=tuple(self.history),
            history_notation=tuple(self.history_notation),
            opening_book=self.opening_book,
            opening_book_enabled=self.opening_book_enabled,
            paused=self.paused,
            redo_stack=tuple(self.redo_stack),
            rule_decision=self.rule_decision,
            search_depths=dict(self.search_depths),
            search_side=self.search_side,
            side_evaluator=dict(self.side_evaluator),
            side_is_computer=dict(self.side_is_computer),
            side_scores=dict(self.side_scores),
            sound_style=self.sound_style,
            status=self.status,
            variation_enabled=self.variation_enabled,
        )

    def _debug_panel_state(self) -> DebugPanelState:
        return DebugPanelState(
            current_search_trace=self.current_search_trace,
            search_traces=tuple(self.search_traces),
            _active_engine_side=self._active_engine_side,
            awaiting_engine=self.awaiting_engine,
            time_limit=self.time_limit,
            red_time=self._current_side_time(RED),
            black_time=self._current_side_time(BLACK),
            copy_button_text=self.copy_button_text,
            search_side=self.search_side,
        )

    def draw(self) -> None:
        now_ms = pygame.time.get_ticks()
        self.board.present(
            BoardPicture(
                self.position,
                self.selected,
                tuple(self.selected_targets),
                self.last_move,
                self.board_flipped,
            )
        )
        for sound_kind in self.board.draw(now_ms):
            self.sound.play(sound_kind)
        self.screen.fill(BACKGROUND)
        self._blit(
            self.screen,
            self.board.surface,
            (BOARD_VIEW_LEFT, BOARD_VIEW_TOP),
        )
        self.info_panel.draw(self._info_panel_state())
        self._blit(
            self.screen,
            self.info_panel.surface,
            (INFO_PANEL_VIEW_LEFT, INFO_PANEL_VIEW_TOP),
        )
        self.debug_panel.draw(self._debug_panel_state())
        self._blit(
            self.screen,
            self.debug_panel.surface,
            (DEBUG_PANEL_VIEW_LEFT, DEBUG_PANEL_VIEW_TOP),
        )












































    def run(self) -> None:
        try:
            while self.running:
                for event in pygame.event.get():
                    self.handle_event(event)
                self.process_engine_events()
                self.draw()
                pygame.display.flip()
                self.clock.tick(60)
        finally:
            seen = set()
            for engine in tuple(self.engines.values()):
                if id(engine) in seen:
                    continue
                seen.add(id(engine))
                engine.close()
            pygame.quit()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Chinese chess pygame interface")
    parser.add_argument("--headless", action="store_true", help="create a hidden window")
    parser.add_argument(
        "--sound",
        choices=("classic", "wood"),
        default="classic",
        help="sound style: classic chime or wooden click",
    )
    parser.add_argument(
        "--nnue-model",
        type=Path,
        help="local NNUE weight file available from the evaluator switch",
    )
    args = parser.parse_args(argv)
    try:
        ChessApp(
            show_window=not args.headless,
            sound_style=args.sound,
            nnue_model=args.nnue_model,
        ).run()
    except Exception as exc:
        print("gui error: {}".format(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
