from __future__ import annotations

import argparse
import ctypes
import json
import math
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
WINDOW_HEIGHT = 700
PANEL_TOP = BOARD_TOP - BOARD_FRAME_MARGIN
PANEL_BOTTOM = BOARD_BOTTOM + BOARD_FRAME_MARGIN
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


class _ScaledSurface:
    __slots__ = ("native", "scale")

    def __init__(self, native: pygame.Surface, scale: float) -> None:
        self.native = native
        self.scale = scale

    def get_width(self) -> int:
        return max(1, round(self.native.get_width() / self.scale))

    def get_height(self) -> int:
        return max(1, round(self.native.get_height() / self.scale))

    def get_size(self) -> Tuple[int, int]:
        return (self.get_width(), self.get_height())

    def get_rect(self, *args: object, **kwargs: object) -> pygame.Rect:
        rect = pygame.Rect(0, 0, *self.get_size())
        if args:
            first = args[0]
            if isinstance(first, pygame.Rect):
                rect.topleft = first.topleft
            else:
                rect.topleft = first
            if len(args) > 1:
                rect.size = args[1]
        for name, value in kwargs.items():
            setattr(rect, name, value)
        return rect

    def get_bounding_rect(self) -> pygame.Rect:
        ink = self.native.get_bounding_rect()
        left = round(ink.left / self.scale)
        top = round(ink.top / self.scale)
        right = round(ink.right / self.scale)
        bottom = round(ink.bottom / self.scale)
        return pygame.Rect(
            left,
            top,
            max(1, right - left),
            max(1, bottom - top),
        )

    def set_alpha(self, alpha: int) -> None:
        self.native.set_alpha(alpha)


class _ScaledFont:
    __slots__ = ("native", "scale")

    def __init__(self, native: pygame.font.Font, scale: float) -> None:
        self.native = native
        self.scale = scale

    def render(
        self,
        text: str,
        antialias: bool,
        color: Tuple[int, int, int],
    ) -> _ScaledSurface:
        return _ScaledSurface(
            self.native.render(text, antialias, color),
            self.scale,
        )

    def size(self, text: str) -> Tuple[int, int]:
        width, height = self.native.size(text)
        return (
            max(1, round(width / self.scale)),
            max(1, round(height / self.scale)),
        )

    def get_height(self) -> int:
        return max(1, round(self.native.get_height() / self.scale))

    def get_ascent(self) -> int:
        return max(1, round(self.native.get_ascent() / self.scale))


def _font_scale(size: int, scale: float) -> int:
    return max(1, round(size * scale))


def _font(size: int, bold: bool = False, scale: float = 1.0) -> _ScaledFont:
    pixel_size = _font_scale(size, scale)
    for name in (
        "microsoftyahei",
        "simhei",
        "notosanscjksc",
        "wenquanyizenhei",
    ):
        path = pygame.font.match_font(name, bold=bold)
        if path:
            return _ScaledFont(pygame.font.Font(path, pixel_size), scale)
    return _ScaledFont(
        pygame.font.SysFont(None, pixel_size, bold=bold),
        scale,
    )


def _font_from_path(
    path: Path,
    size: int,
    scale: float,
) -> _ScaledFont:
    return _ScaledFont(
        pygame.font.Font(str(path), _font_scale(size, scale)),
        scale,
    )


def _tabular_font(size: int, scale: float = 1.0) -> _ScaledFont:
    for name in (
        "consolas",
        "lucidaconsole",
        "couriernew",
        "dejavusansmono",
        "notosansmono",
        "liberationmono",
    ):
        path = pygame.font.match_font(name)
        if path:
            return _ScaledFont(
                pygame.font.Font(path, _font_scale(size, scale)),
                scale,
            )
    return _font(size, scale=scale)


def _enable_windows_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        set_context = ctypes.windll.user32.SetProcessDpiAwarenessContext
        set_context.argtypes = [ctypes.c_void_p]
        set_context.restype = ctypes.c_bool
        if set_context(ctypes.c_void_p(-4)):
            return
    except (AttributeError, OSError):
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except (AttributeError, OSError):
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except (AttributeError, OSError):
        pass


def _windows_dpi(window_handle: Optional[int] = None) -> int:
    if sys.platform != "win32":
        return 96
    try:
        if window_handle:
            get_dpi = ctypes.windll.user32.GetDpiForWindow
            get_dpi.argtypes = [ctypes.c_void_p]
            get_dpi.restype = ctypes.c_uint
            dpi = int(get_dpi(ctypes.c_void_p(window_handle)))
            if dpi > 0:
                return dpi
    except (AttributeError, OSError):
        pass
    try:
        get_dpi = ctypes.windll.user32.GetDpiForSystem
        get_dpi.restype = ctypes.c_uint
        dpi = int(get_dpi())
        if dpi > 0:
            return dpi
    except (AttributeError, OSError):
        pass
    try:
        return int(ctypes.windll.user32.GetDeviceCaps(0, 88))
    except (AttributeError, OSError):
        return 96


def _dpi_scale(dpi: int) -> float:
    if dpi < 48 or dpi > 960:
        return 1.0
    return max(0.75, dpi / 96.0)


def _square_center(
    row: int,
    col: int,
    flipped: bool = False,
) -> Tuple[int, int]:
    display_row = row if flipped else BOARD_HEIGHT - 1 - row
    display_col = BOARD_WIDTH - 1 - col if flipped else col
    return (
        BOARD_LEFT + display_col * CELL_SIZE,
        BOARD_TOP + display_row * CELL_SIZE,
    )


def _screen_to_square(
    x: int,
    y: int,
    flipped: bool = False,
) -> Optional[Tuple[int, int]]:
    col_float = (x - BOARD_LEFT) / CELL_SIZE
    screen_row_float = (y - BOARD_TOP) / CELL_SIZE
    col = round(col_float)
    screen_row = round(screen_row_float)
    if not (0 <= col < BOARD_WIDTH and 0 <= screen_row < BOARD_HEIGHT):
        return None
    if abs(x - (BOARD_LEFT + col * CELL_SIZE)) > CELL_SIZE * 0.42:
        return None
    if abs(y - (BOARD_TOP + screen_row * CELL_SIZE)) > CELL_SIZE * 0.42:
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


class _CalloutStyle(NamedTuple):
    size: int
    fill: Tuple[int, int, int]
    outline: Tuple[int, int, int]
    shadow: Tuple[int, int, int]
    duration_ms: Optional[int]
    start_scale: float
    drop_px: int


CALLOUT_STYLES: Dict[str, _CalloutStyle] = {
    "将军": _CalloutStyle(
        126,
        RED_COLOR,
        (82, 43, 23),
        (45, 25, 15),
        1050,
        1.07,
        9,
    ),
    "绝杀": _CalloutStyle(
        148,
        (132, 22, 25),
        (247, 218, 158),
        (45, 23, 15),
        None,
        1.12,
        14,
    ),
    "困毙": _CalloutStyle(
        136,
        (151, 42, 34),
        (244, 218, 163),
        (54, 28, 20),
        None,
        1.09,
        11,
    ),
    "红胜": _CalloutStyle(
        132,
        (168, 42, 37),
        (247, 224, 177),
        (54, 28, 20),
        None,
        1.08,
        10,
    ),
    "黑胜": _CalloutStyle(
        132,
        (39, 40, 44),
        (245, 222, 173),
        (61, 39, 23),
        None,
        1.08,
        10,
    ),
    "和棋": _CalloutStyle(
        126,
        (82, 78, 71),
        (239, 225, 196),
        (48, 38, 29),
        None,
        1.05,
        7,
    ),
}


class _BoardCallout(NamedTuple):
    text: str
    started_ms: int
    duration_ms: Optional[int]


class _InkFleck(NamedTuple):
    angle_offset: float
    distance: float
    radius: int
    delay_ms: int
    lifetime_ms: int
    stretched: bool


class _CaptureEffect(NamedTuple):
    moving_piece: int
    captured_piece: int
    from_square: int
    to_square: int
    started_ms: int
    duration_ms: int
    flecks: Tuple[_InkFleck, ...]


class _LandingEffect(NamedTuple):
    square: int
    piece: int
    started_ms: int
    duration_ms: int


class _ScheduledSound(NamedTuple):
    play_at_ms: int
    kind: str


class _MoveStep(NamedTuple):
    move: Move
    captured_piece: Optional[int]


class _ReplayStep(NamedTuple):
    before_position: Position
    after_position: Position
    moving_piece: int
    start_square: int
    end_square: int


class _ReplayMotion(NamedTuple):
    steps: Tuple[_ReplayStep, ...]
    started_ms: int
    move_ms: int
    movement_ms: int
    appendable: bool


class _AttentionMark(NamedTuple):
    square: int
    piece: int
    added_ms: int
    fade_started_ms: Optional[int]


class _EdgeChip(NamedTuple):
    angle: float
    distance: float
    size: int
    delay_ms: int
    lifetime_ms: int
    spin: float
    ivory: bool


EDGE_CHIPS = (
    _EdgeChip(math.radians(-145), 24, 3, 0, 210, 7.0, False),
    _EdgeChip(math.radians(-52), 27, 3, 18, 230, -6.0, True),
    _EdgeChip(math.radians(138), 22, 2, 4, 200, 8.0, False),
    _EdgeChip(math.radians(48), 26, 3, 24, 225, -7.5, True),
    _EdgeChip(math.radians(176), 18, 2, 36, 190, 6.0, True),
    _EdgeChip(math.radians(-5), 21, 2, 42, 200, -8.0, False),
    _EdgeChip(math.radians(-104), 29, 3, 12, 235, 5.0, False),
    _EdgeChip(math.radians(95), 24, 3, 28, 220, -5.5, False),
)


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
        _enable_windows_dpi_awareness()
        pygame.init()
        if APP_ICON_PATH.exists():
            pygame.display.set_icon(pygame.image.load(str(APP_ICON_PATH)))
        pygame.display.set_caption("中国象棋")
        flags = 0 if show_window else pygame.HIDDEN
        self._show_window = show_window
        self._window_flags = flags
        self.ui_scale = _dpi_scale(_windows_dpi()) if show_window else 1.0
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
        self.board_callout: Optional[_BoardCallout] = None
        self.capture_effects: List[_CaptureEffect] = []
        self.landing_effects: List[_LandingEffect] = []
        self.scheduled_sounds: List[_ScheduledSound] = []
        self.replay_motion: Optional[_ReplayMotion] = None
        self.attention_marks: Dict[int, _AttentionMark] = {}
        self._build_render_resources()
        if nnue_model is not None:
            self.nnue_model = Path(nnue_model).resolve()
            if not self.nnue_model.is_file():
                raise FileNotFoundError(
                    "NNUE model does not exist: {}".format(self.nnue_model)
                )
        elif DEFAULT_NNUE_MODEL.is_file():
            self.nnue_model = DEFAULT_NNUE_MODEL.resolve()
        else:
            self.nnue_model = None
        self._provided_engine = engine
        self.engine = engine if engine is not None else EngineClient()
        self.engines: Dict[int, object] = {BLACK: self.engine}
        self._applied_evaluator = {BLACK: "baseline"}
        if engine is not None:
            self.engines[RED] = engine
            self._applied_evaluator[RED] = "baseline"
        self.side_is_computer = {RED: False, BLACK: True}
        self.side_evaluator = {RED: "baseline", BLACK: "baseline"}
        self.search_depths = {
            RED: DEFAULT_SEARCH_DEPTH,
            BLACK: DEFAULT_SEARCH_DEPTH,
        }
        self.side_scores: Dict[int, Optional[int]] = {
            RED: None,
            BLACK: None,
        }
        self._engine_search_id: Optional[int] = None
        self._active_engine_side: Optional[int] = None
        self.board_flipped = False
        self.paused = False
        self.history_follow_latest = True
        self.history_first_row = 0
        self.history_visible_rows = 1
        self.history_viewport = pygame.Rect(PANEL_LEFT, 0, 0, 0)
        self.history_latest_button = pygame.Rect(0, 0, 0, 0)
        self.sound_styles = {
            "classic": sound if sound is not None else SoundBank(),
            "wood": sound if sound is not None else WoodSoundBank(),
        }
        self.sound_style = sound_style if sound_style in self.sound_styles else "classic"
        self.sound = self.sound_styles[self.sound_style]
        self.running = True
        self.time_limit = DEFAULT_TIME_LIMIT
        self.side_elapsed: Dict[int, float] = {RED: 0.0, BLACK: 0.0}
        self.side_time_checkpoints: List[Tuple[float, float]] = [(0.0, 0.0)]
        self.turn_started_at: Optional[float] = None
        self.game_timer_started = False
        self._opening_book_rng = random.Random()
        self.opening_book: Optional[PlayBook] = opening_book
        if self.opening_book is None:
            requested_book_path = (
                DEFAULT_PLAY_BOOK_PATH
                if opening_book_path is _DEFAULT_OPENING_BOOK
                else opening_book_path
            )
            if requested_book_path is not None:
                try:
                    self.opening_book = PlayBook.load(Path(requested_book_path))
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

        self.time_label_x = DEBUG_PANEL_LEFT
        self.time_minus_button = pygame.Rect(
            DEBUG_PANEL_LEFT + 68,
            110,
            DEPTH_BUTTON_WIDTH,
            CONTROL_HEIGHT,
        )
        self.time_value_box = pygame.Rect(
            self.time_minus_button.right + DEPTH_CONTROL_GAP,
            110,
            TIME_VALUE_WIDTH,
            CONTROL_HEIGHT,
        )
        self.time_plus_button = pygame.Rect(
            self.time_value_box.right + DEPTH_CONTROL_GAP,
            110,
            DEPTH_BUTTON_WIDTH,
            CONTROL_HEIGHT,
        )
        self.black_time_right_x = DEBUG_PANEL_RIGHT - 16
        self.red_black_time_gap = 14
        self.sound_wood_button = pygame.Rect(
            CONTROL_RIGHT - TOGGLE_SEGMENT_WIDTH,
            CONTROL_TOP,
            TOGGLE_SEGMENT_WIDTH,
            CONTROL_HEIGHT,
        )
        self.sound_classic_button = pygame.Rect(
            self.sound_wood_button.left - TOGGLE_SEGMENT_GAP - TOGGLE_SEGMENT_WIDTH,
            CONTROL_TOP,
            TOGGLE_SEGMENT_WIDTH,
            CONTROL_HEIGHT,
        )
        button_top = PANEL_BOTTOM - INFO_FOOTER_BOTTOM_MARGIN
        footer_button_width = 96
        inner_width = PANEL_RIGHT - 16 - PANEL_LEFT
        footer_button_gap = (
            inner_width - footer_button_width * 4
        ) / 3
        footer_button_lefts = [
            PANEL_LEFT
            + round(index * (footer_button_width + footer_button_gap))
            for index in range(4)
        ]
        self.undo_button = pygame.Rect(
            footer_button_lefts[0],
            button_top,
            footer_button_width,
            42,
        )
        self.redo_button = pygame.Rect(
            footer_button_lefts[1],
            button_top,
            footer_button_width,
            42,
        )
        self.reset_button = pygame.Rect(
            footer_button_lefts[2],
            button_top,
            footer_button_width,
            42,
        )
        self.stop_button = pygame.Rect(
            footer_button_lefts[3],
            button_top,
            footer_button_width,
            42,
        )
        self.copy_diagnostics_button = pygame.Rect(
            DEBUG_PANEL_RIGHT - 16 - 112,
            CONTROL_TOP,
            112,
            CONTROL_HEIGHT,
        )
        self.load_button = pygame.Rect(
            PANEL_LEFT + 132,
            CONTROL_TOP,
            62,
            CONTROL_HEIGHT,
        )
        self.flip_button = pygame.Rect(
            self.load_button.right + 4,
            CONTROL_TOP,
            62,
            CONTROL_HEIGHT,
        )
        self.opening_book_button = pygame.Rect(
            self.flip_button.right + 4,
            CONTROL_TOP,
            62,
            CONTROL_HEIGHT,
        )
        self.variation_button = pygame.Rect(
            self.opening_book_button.right + 4,
            CONTROL_TOP,
            44,
            CONTROL_HEIGHT,
        )
        seat_width = (inner_width - SEAT_GAP) // 2
        self.seat_cards = {
            RED: pygame.Rect(PANEL_LEFT, SEAT_TOP, seat_width, SEAT_HEIGHT),
            BLACK: pygame.Rect(
                PANEL_LEFT + seat_width + SEAT_GAP,
                SEAT_TOP,
                seat_width,
                SEAT_HEIGHT,
            ),
        }
        self.seat_mode_buttons: Dict[
            int,
            Dict[str, pygame.Rect],
        ] = {}
        self.seat_depth_buttons: Dict[
            int,
            Dict[str, pygame.Rect],
        ] = {}
        self.seat_depth_value_boxes: Dict[int, pygame.Rect] = {}
        for side, card in self.seat_cards.items():
            mode_left = card.left + 68
            mode_width = 48
            mode_gap = 2
            self.seat_mode_buttons[side] = {
                "human": pygame.Rect(
                    mode_left,
                    card.top + 8,
                    mode_width,
                    SEAT_BUTTON_HEIGHT,
                ),
                "baseline": pygame.Rect(
                    mode_left + mode_width + mode_gap,
                    card.top + 8,
                    mode_width,
                    SEAT_BUTTON_HEIGHT,
                ),
                "nnue": pygame.Rect(
                    mode_left + 2 * (mode_width + mode_gap),
                    card.top + 8,
                    mode_width,
                    SEAT_BUTTON_HEIGHT,
                ),
            }
            minus = pygame.Rect(
                mode_left,
                card.top + 42,
                mode_width,
                SEAT_BUTTON_HEIGHT,
            )
            value = pygame.Rect(
                minus.right + mode_gap,
                minus.top,
                mode_width,
                SEAT_BUTTON_HEIGHT,
            )
            plus = pygame.Rect(
                value.right + mode_gap,
                minus.top,
                mode_width,
                SEAT_BUTTON_HEIGHT,
            )
            self.seat_depth_buttons[side] = {
                "minus": minus,
                "plus": plus,
            }
            self.seat_depth_value_boxes[side] = value
        self.copy_button_text = "复制诊断"
        self.loaded_game: Optional[Opening] = None
        self.reset_game()

    def _engine_for(self, side: int) -> object:
        engine = self.engines.get(side)
        if engine is not None:
            return engine
        mode = self.side_evaluator[side]
        model = self.nnue_model if mode == "nnue" else None
        engine = EngineClient(nnue_model=model)
        self.engines[side] = engine
        self._applied_evaluator[side] = mode
        return engine

    def _cancel_current_search(self) -> None:
        side = self._active_engine_side
        if side is not None:
            self.side_scores[side] = None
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
            self.turn_started_at = time.perf_counter()

    def _start_turn_timer(self) -> None:
        if (
            self.game_timer_started
            and not self.side_is_computer[self.position.side]
        ):
            self._start_clock()

    def _freeze_turn_timer(self) -> None:
        if self.turn_started_at is None:
            return
        elapsed = max(0.0, time.perf_counter() - self.turn_started_at)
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
                time.perf_counter() - self.turn_started_at,
            )
        return max(0.0, elapsed)

    @staticmethod
    def _format_elapsed_time(seconds: float) -> str:
        total = int(max(0.0, seconds))
        hours, remainder = divmod(total, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return "{}:{:02d}:{:02d}".format(hours, minutes, seconds)
        return "{:02d}:{:02d}".format(minutes, seconds)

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

    def _reset_history_view(self) -> None:
        self.history_follow_latest = True
        self.history_first_row = 0

    def _show_board_callout(
        self,
        text: str,
        started_ms: Optional[int] = None,
    ) -> None:
        self.board_callout = _BoardCallout(
            text,
            pygame.time.get_ticks() if started_ms is None else started_ms,
            CALLOUT_STYLES[text].duration_ms,
        )

    def _clear_board_callout(self) -> None:
        self.board_callout = None

    def _clear_capture_effects(self) -> None:
        self.capture_effects = []

    def _clear_landing_effects(self) -> None:
        self.landing_effects = []

    def _clear_scheduled_sounds(self) -> None:
        self.scheduled_sounds = []

    def _schedule_sound(self, kind: str, play_at_ms: int) -> None:
        self.scheduled_sounds.append(
            _ScheduledSound(play_at_ms, kind)
        )

    def _flush_scheduled_sounds(self, now_ms: int) -> None:
        due = []
        remaining = []
        for scheduled in self.scheduled_sounds:
            if scheduled.play_at_ms <= now_ms:
                due.append(scheduled)
            else:
                remaining.append(scheduled)
        self.scheduled_sounds = remaining
        for scheduled in sorted(
            due,
            key=lambda item: item.play_at_ms,
        ):
            self.sound.play(scheduled.kind)

    def _clear_replay_motion(self) -> None:
        self.replay_motion = None

    def _clear_attention_marks(self) -> None:
        self.attention_marks = {}

    def _make_capture_effect(
        self,
        move: Move,
        captured_piece: int,
        started_ms: int,
    ) -> _CaptureEffect:
        rng = random.Random(
            (move.from_square + 1) * 1009
            + (move.to_square + 1) * 9176
            + (captured_piece + 1) * 37
        )
        flecks = []
        for index in range(8):
            angle_offset = (
                -2.35
                + 4.7 * index / 7
                + rng.uniform(-0.16, 0.16)
            )
            flecks.append(
                _InkFleck(
                    angle_offset,
                    rng.uniform(20.0, 38.0),
                    rng.randint(3, 5),
                    rng.randint(35, 80),
                    rng.randint(185, 230),
                    rng.random() < 0.3,
                )
            )
        return _CaptureEffect(
            move.piece,
            captured_piece,
            move.from_square,
            move.to_square,
            started_ms,
            CAPTURE_EFFECT_DURATION_MS,
            tuple(flecks),
        )

    def _refresh_capture_effects(self, now_ms: int) -> None:
        self.capture_effects = [
            effect
            for effect in self.capture_effects
            if now_ms < effect.started_ms + effect.duration_ms
        ]

    def _refresh_landing_effects(self, now_ms: int) -> None:
        self.landing_effects = [
            effect
            for effect in self.landing_effects
            if now_ms < effect.started_ms + effect.duration_ms
        ]

    def _start_replay_motion(
        self,
        steps: Sequence[_MoveStep],
        base_position: Position,
        forward: bool,
    ) -> None:
        self._clear_capture_effects()
        self._clear_landing_effects()
        self._clear_scheduled_sounds()
        if not steps:
            self._clear_replay_motion()
            return
        started_ms = pygame.time.get_ticks()
        probe = Position.from_fen(base_position.fen())
        forward_records = []
        for step in steps:
            before = Position.from_fen(probe.fen())
            move = step.move
            captured = probe.piece_at(move.to_square)
            probe.push(move)
            after = Position.from_fen(probe.fen())
            forward_records.append((before, after, move, captured))

        replay_steps = []
        movement_ms = len(forward_records) * MOVE_ANIMATION_MS
        if forward:
            for index, (before, after, move, captured) in enumerate(
                forward_records
            ):
                arrival_ms = (
                    started_ms
                    + (index + 1) * MOVE_ANIMATION_MS
                )
                replay_steps.append(
                    _ReplayStep(
                        before,
                        after,
                        move.piece,
                        move.from_square,
                        move.to_square,
                    )
                )
                self.landing_effects.append(
                    _LandingEffect(
                        move.to_square,
                        move.piece,
                        arrival_ms,
                        LANDING_EFFECT_DURATION_MS,
                    )
                )
                if (
                    index == len(forward_records) - 1
                    and self.game_over
                ):
                    sound_kind = "win"
                elif captured is not None:
                    sound_kind = "capture"
                else:
                    sound_kind = "move"
                self._schedule_sound(sound_kind, arrival_ms)
                if captured is None:
                    continue
                effect = self._make_capture_effect(
                    move,
                    captured,
                    arrival_ms,
                )
                self.capture_effects.append(effect)
        else:
            for index, (before, after, move, _) in enumerate(
                reversed(forward_records)
            ):
                replay_steps.append(
                    _ReplayStep(
                        after,
                        before,
                        move.piece,
                        move.to_square,
                        move.from_square,
                    )
                )
                self.landing_effects.append(
                    _LandingEffect(
                        move.from_square,
                        move.piece,
                        started_ms
                        + (index + 1) * MOVE_ANIMATION_MS,
                        LANDING_EFFECT_DURATION_MS,
                    )
                )
        self.replay_motion = _ReplayMotion(
            tuple(replay_steps),
            started_ms,
            MOVE_ANIMATION_MS,
            movement_ms,
            forward,
        )

    def _enqueue_live_move(
        self,
        move: Move,
        captured_piece: Optional[int],
        before_position: Position,
    ) -> None:
        now_ms = pygame.time.get_ticks()
        probe = Position.from_fen(before_position.fen())
        probe.push(move)
        after_position = Position.from_fen(probe.fen())
        replay_step = _ReplayStep(
            before_position,
            after_position,
            move.piece,
            move.from_square,
            move.to_square,
        )
        motion = self.replay_motion
        if (
            motion is not None
            and motion.appendable
            and now_ms < motion.started_ms + motion.movement_ms
        ):
            step_start_ms = motion.started_ms + motion.movement_ms
            self.replay_motion = motion._replace(
                steps=motion.steps + (replay_step,),
                movement_ms=motion.movement_ms + MOVE_ANIMATION_MS,
            )
        else:
            self._clear_replay_motion()
            step_start_ms = now_ms
            self.replay_motion = _ReplayMotion(
                (replay_step,),
                now_ms,
                MOVE_ANIMATION_MS,
                MOVE_ANIMATION_MS,
                True,
            )
        arrival_ms = step_start_ms + MOVE_ANIMATION_MS
        self.landing_effects.append(
            _LandingEffect(
                move.to_square,
                move.piece,
                arrival_ms,
                LANDING_EFFECT_DURATION_MS,
            )
        )
        if captured_piece is not None:
            self.capture_effects.append(
                self._make_capture_effect(
                    move,
                    captured_piece,
                    arrival_ms,
                )
            )

    def _replay_frame(
        self,
        now_ms: int,
    ) -> Optional[Tuple[_ReplayStep, float]]:
        motion = self.replay_motion
        if motion is None:
            return None
        elapsed = max(0, now_ms - motion.started_ms)
        if elapsed >= motion.movement_ms:
            return None
        step_index = min(
            len(motion.steps) - 1,
            elapsed // motion.move_ms,
        )
        local_elapsed = elapsed - step_index * motion.move_ms
        progress = min(1.0, local_elapsed / motion.move_ms)
        return motion.steps[step_index], progress

    def _latest_move_arrival_ms(self) -> int:
        motion = self.replay_motion
        if motion is None:
            return pygame.time.get_ticks()
        return motion.started_ms + motion.movement_ms

    def _refresh_replay_motion(self, now_ms: int) -> None:
        motion = self.replay_motion
        if (
            motion is not None
            and now_ms - motion.started_ms >= motion.movement_ms
        ):
            self._clear_replay_motion()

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
            self._clear_board_callout()
            return
        self._show_board_callout(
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
        self._clear_board_callout()
        self._clear_capture_effects()
        self._clear_landing_effects()
        self._clear_scheduled_sounds()
        self._clear_replay_motion()
        self._clear_attention_marks()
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
        self._reset_history_view()
        self._maybe_start_computer_search()

    def load_game_file(self, path: Optional[Path] = None) -> bool:
        selected = _choose_game_file() if path is None else path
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
        self._clear_board_callout()
        self._clear_capture_effects()
        self._clear_landing_effects()
        self._clear_scheduled_sounds()
        self._clear_replay_motion()
        self._clear_attention_marks()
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
        self._reset_history_view()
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
                    score = _parse_info(line).get("score")
                    if score is not None:
                        side_scores[side] = int(score)
                        break
                if side_scores[side] is not None:
                    break
        self.side_scores = side_scores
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
                _MoveStep(move, probe.piece_at(move.to_square))
            )
            probe.push(move)
        self.redo_stack.append(self._game_snapshot(tuple(redo_steps)))
        self._cancel_current_search()
        self._clear_board_callout()
        self._clear_capture_effects()
        self._clear_replay_motion()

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
        self._reset_history_view()
        self._start_replay_motion(redo_steps, position, forward=False)
        if self.side_is_computer[self.position.side]:
            self.paused = True
        self._start_turn_timer()
        self._maybe_start_computer_search()

    def _game_snapshot(
        self,
        redo_steps: Sequence[_MoveStep] = (),
    ) -> _GameSnapshot:
        return _GameSnapshot(
            self.position.fen(),
            tuple(self.history),
            tuple(self.history_notation),
            self.last_move,
            dict(self.engine_info),
            dict(self.side_scores),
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
        self._clear_board_callout()
        self._clear_capture_effects()
        self._clear_replay_motion()
        self._clear_attention_marks()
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
        self.search_traces = list(snapshot.search_traces)
        self.current_search_trace = None
        self.search_root_fen = snapshot.search_root_fen
        self.search_side = snapshot.search_side
        self.copy_button_text = "复制诊断"
        self.awaiting_engine = False
        self._active_engine_side = None
        self._engine_search_id = None
        self.status = snapshot.status
        self._reset_history_view()
        self._start_replay_motion(
            snapshot.redo_steps,
            base_position,
            forward=True,
        )
        if self.game_over:
            self._sync_terminal_callout(self._latest_move_arrival_ms())
        else:
            self._clear_board_callout()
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
            self.replay_motion is not None
            and not self.replay_motion.appendable
        ):
            self._clear_replay_motion()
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
        self._enqueue_live_move(
            move,
            captured_piece,
            before_position,
        )
        if self._evaluate_after_move():
            return
        self._schedule_sound(
            "capture" if captured_piece is not None else "move",
            self._latest_move_arrival_ms(),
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
        if decision.reason == MUTUAL_CHECK_DRAW:
            return "双方长将，和棋"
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
                self._show_board_callout(
                    "将军",
                    self._latest_move_arrival_ms(),
                )
            return False
        self.rule_decision = decision
        self.game_over = True
        self.awaiting_engine = False
        self._active_engine_side = None
        self._engine_search_id = None
        self.status = self._rule_status(decision)
        self._sync_terminal_callout(self._latest_move_arrival_ms())
        self._schedule_sound("win", self._latest_move_arrival_ms())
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
        self._enqueue_live_move(
            move,
            captured_piece,
            before_position,
        )
        if self._evaluate_after_move():
            return
        self._schedule_sound(
            "capture" if captured_piece is not None else "move",
            self._latest_move_arrival_ms(),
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
            if self._opening_book_used:
                self._variation_window_start = len(self.history) + 1
                self._variation_window_end = (
                    len(self.history)
                    + BOOK_EXIT_ROOT_PERTURBATION_PLIES
                )
            else:
                self._variation_window_start = (
                    DEFAULT_ROOT_PERTURBATION_START_PLY
                )
                self._variation_window_end = (
                    DEFAULT_ROOT_PERTURBATION_END_PLY
                )
        engine = self._engine_for(side)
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
        self.game_timer_started = True
        self._start_clock()
        self.search_root_fen = self.position.fen()
        self.search_side = side
        self.current_search_trace = trace
        self._active_engine_side = side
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
                    self._pending_variation_move is None
                    or self._pending_variation_side is None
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
                        self._pending_variation_event = (
                            self._root_event_from_dict(payload)
                        )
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
            self.sound.play("win")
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
                opening_scatter=not self._opening_book_used,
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
                            config.opening_scatter,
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
        event = self._pending_variation_event
        self._pending_variation_move = None
        self._pending_variation_event = None
        self._pending_variation_side = None
        if move is None:
            return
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
        self._enqueue_live_move(
            move,
            captured_piece,
            before_position,
        )
        if self._evaluate_after_move():
            return
        self._schedule_sound(
            "capture" if captured_piece is not None else "move",
            self._latest_move_arrival_ms(),
        )
        self.status = ""
        self._start_turn_timer()
        self._maybe_start_computer_search()

    def _set_sound_style(self, style: str) -> None:
        if style not in self.sound_styles:
            return
        self.sound_style = style
        self.sound = self.sound_styles[style]
        self.sound.play("move")

    def set_side_controller(self, side: int, is_computer: bool) -> None:
        if self.side_is_computer[side] == is_computer:
            return
        restart_needed = self._active_engine_side == side
        if restart_needed:
            self._cancel_current_search()
        self.side_is_computer[side] = is_computer
        self.side_scores[side] = None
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
        if restart_search:
            self._cancel_current_search()
            self._maybe_start_computer_search()
        elif not self.game_over:
            self.status = ""

    def toggle_board(self) -> None:
        self.board_flipped = not self.board_flipped
        self.selected = None
        self.selected_targets = []

    def _history_row_count(self) -> int:
        rounds = (len(self.history_notation) + 1) // 2
        return (rounds + 1) // 2

    def _scroll_history(self, pages: int) -> None:
        total_rows = self._history_row_count()
        visible_rows = max(1, self.history_visible_rows)
        max_first = max(0, total_rows - visible_rows)
        first = max_first if self.history_follow_latest else self.history_first_row
        first = min(max_first, max(0, first + pages * visible_rows))
        self.history_first_row = first
        self.history_follow_latest = first == max_first

    def _show_latest_history(self) -> None:
        self.history_follow_latest = True
        self.history_first_row = 0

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
            "已复制" if _copy_to_clipboard(report) else "复制失败"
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

    def _adjust_side_depth(self, side: int, delta: int) -> None:
        self.set_side_depth(
            side,
            self.search_depths[side] + delta,
        )

    def _build_render_resources(self) -> None:
        scale = self.ui_scale
        self.title_font = _font(26, bold=True, scale=scale)
        self.body_font = _font(20, scale=scale)
        self.small_font = _font(16, scale=scale)
        self.number_font = _tabular_font(
            DEBUG_NUMBER_FONT_SIZE,
            scale=scale,
        )
        self.control_number_font = _tabular_font(
            DEBUG_CONTROL_NUMBER_FONT_SIZE,
            scale=scale,
        )
        self.depth_number_font = _tabular_font(
            DEPTH_NUMBER_FONT_SIZE,
            scale=scale,
        )
        self.evaluation_text_font = _font(18, bold=True, scale=scale)
        self.river_font = _font(30, bold=True, scale=scale)
        self.piece_highres_font = _font(
            32 * PIECE_SUPERSAMPLE,
            bold=True,
            scale=scale,
        )
        self.callout_surfaces = self._build_callout_surfaces()
        self.effect_layer = self._new_surface(
            (WINDOW_WIDTH, WINDOW_HEIGHT),
            pygame.SRCALPHA,
        )
        self.piece_sprites = self._build_piece_sprites()
        self.attention_marker = self._build_attention_marker()

    def _refresh_ui_scale(self) -> None:
        if not self._show_window or sys.platform != "win32":
            return
        new_scale = _dpi_scale(_windows_dpi(self._window_handle))
        if abs(new_scale - self.ui_scale) < 0.001:
            return
        self.ui_scale = new_scale
        self.screen = pygame.display.set_mode(
            self._size_px((WINDOW_WIDTH, WINDOW_HEIGHT)),
            self._window_flags,
        )
        self._build_render_resources()

    def _px(self, value: float) -> int:
        return int(round(value * self.ui_scale))

    def _point_px(self, point: Sequence[float]) -> Tuple[int, int]:
        return (self._px(point[0]), self._px(point[1]))

    def _size_px(self, size: Sequence[float]) -> Tuple[int, int]:
        return (
            max(1, self._px(size[0])),
            max(1, self._px(size[1])),
        )

    def _rect_px(self, rect: pygame.Rect) -> pygame.Rect:
        left = self._px(rect.left)
        top = self._px(rect.top)
        right = self._px(rect.right)
        bottom = self._px(rect.bottom)
        return pygame.Rect(
            left,
            top,
            max(0, right - left),
            max(0, bottom - top),
        )

    def _point_logical(self, point: Sequence[float]) -> Tuple[int, int]:
        return (
            int(round(point[0] / self.ui_scale)),
            int(round(point[1] / self.ui_scale)),
        )

    def _new_surface(
        self,
        size: Sequence[float],
        flags: int = 0,
    ) -> pygame.Surface:
        return pygame.Surface(self._size_px(size), flags)

    @staticmethod
    def _native_surface(source: object) -> pygame.Surface:
        native = getattr(source, "native", None)
        return native if isinstance(native, pygame.Surface) else source

    def _blit(
        self,
        surface: pygame.Surface,
        source: object,
        destination: object,
    ) -> None:
        native = self._native_surface(source)
        if destination is None:
            position = (0, 0)
        elif isinstance(destination, pygame.Rect):
            position = destination.topleft
        else:
            position = destination
        surface.blit(native, self._point_px(position))

    def _blit_centered(
        self,
        surface: pygame.Surface,
        source: object,
        center: Sequence[float],
    ) -> None:
        native = self._native_surface(source)
        center_x, center_y = self._point_px(center)
        surface.blit(
            native,
            (
                center_x - native.get_width() // 2,
                center_y - native.get_height() // 2,
            ),
        )

    def _draw_rect(
        self,
        surface: pygame.Surface,
        color: object,
        rect: object,
        width: int = 0,
        border_radius: int = 0,
    ) -> None:
        logical_rect = rect if isinstance(rect, pygame.Rect) else pygame.Rect(rect)
        pygame.draw.rect(
            surface,
            color,
            self._rect_px(logical_rect),
            max(1, self._px(width)) if width else 0,
            border_radius=max(0, self._px(border_radius)),
        )

    def _draw_line(
        self,
        surface: pygame.Surface,
        color: object,
        start: Sequence[float],
        end: Sequence[float],
        width: int = 1,
    ) -> None:
        pygame.draw.line(
            surface,
            color,
            self._point_px(start),
            self._point_px(end),
            max(1, self._px(width)),
        )

    def _draw_circle(
        self,
        surface: pygame.Surface,
        color: object,
        center: Sequence[float],
        radius: float,
        width: int = 0,
    ) -> None:
        pygame.draw.circle(
            surface,
            color,
            self._point_px(center),
            max(1, self._px(radius)),
            max(1, self._px(width)) if width else 0,
        )

    def _draw_polygon(
        self,
        surface: pygame.Surface,
        color: object,
        points: Sequence[Sequence[float]],
    ) -> None:
        pygame.draw.polygon(
            surface,
            color,
            [self._point_px(point) for point in points],
        )

    def _draw_ellipse(
        self,
        surface: pygame.Surface,
        color: object,
        rect: object,
        width: int = 0,
    ) -> None:
        logical_rect = rect if isinstance(rect, pygame.Rect) else pygame.Rect(rect)
        pygame.draw.ellipse(
            surface,
            color,
            self._rect_px(logical_rect),
            max(1, self._px(width)) if width else 0,
        )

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
                self._scroll_history(-1)
            elif event.key == pygame.K_PAGEDOWN:
                self._scroll_history(1)
            elif event.key == pygame.K_HOME:
                self.history_follow_latest = False
                self.history_first_row = 0
            elif event.key == pygame.K_END:
                self._show_latest_history()
        elif event.type == pygame.MOUSEWHEEL:
            mouse_position = self._point_logical(pygame.mouse.get_pos())
            if (
                self.history_viewport.collidepoint(mouse_position)
                and self._history_row_count() > self.history_visible_rows
            ):
                self._scroll_history(-1 if event.y > 0 else 1)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            event.pos = self._point_logical(event.pos)
            if self.undo_button.collidepoint(event.pos):
                self.undo_move()
                return
            if self.redo_button.collidepoint(event.pos):
                self.redo_move()
                return
            if self.reset_button.collidepoint(event.pos):
                self.reset_game()
                return
            if self.load_button.collidepoint(event.pos):
                self.load_game_file()
                return
            if self.stop_button.collidepoint(event.pos):
                self.toggle_pause()
                return
            if self.flip_button.collidepoint(event.pos):
                self.toggle_board()
                return
            if self.opening_book_button.collidepoint(event.pos):
                self.toggle_opening_book()
                return
            if self.variation_button.collidepoint(event.pos):
                self.toggle_variation()
                return
            if (
                not self.history_follow_latest
                and self.history_latest_button.collidepoint(event.pos)
            ):
                self._show_latest_history()
                return
            for side in (RED, BLACK):
                for mode in ("human", "baseline", "nnue"):
                    if self.seat_mode_buttons[side][mode].collidepoint(
                        event.pos
                    ):
                        self._select_seat_mode(side, mode)
                        return
                if self.side_is_computer[side]:
                    for action, delta in (
                        ("minus", -1),
                        ("plus", 1),
                    ):
                        if self.seat_depth_buttons[side][
                            action
                        ].collidepoint(event.pos):
                            self._adjust_side_depth(side, delta)
                            return
            if self.copy_diagnostics_button.collidepoint(event.pos):
                self.copy_diagnostics()
                return
            if self.time_minus_button.collidepoint(event.pos):
                value = max(
                    MIN_TIME_LIMIT,
                    self.time_limit - TIME_LIMIT_STEP,
                )
                if value > 0 or all(
                    depth > 0 for depth in self.search_depths.values()
                ):
                    self.time_limit = value
                    self.copy_button_text = "复制诊断"
                return
            if self.time_plus_button.collidepoint(event.pos):
                self.time_limit = min(
                    MAX_TIME_LIMIT,
                    self.time_limit + TIME_LIMIT_STEP,
                )
                self.copy_button_text = "复制诊断"
                return
            if self.sound_classic_button.collidepoint(event.pos):
                self._set_sound_style("classic")
                return
            if self.sound_wood_button.collidepoint(event.pos):
                self._set_sound_style("wood")
                return
            square = _screen_to_square(*event.pos, flipped=self.board_flipped)
            if square is not None:
                self.handle_square_click(*square)

    def draw(self) -> None:
        self._flush_scheduled_sounds(pygame.time.get_ticks())
        self.screen.fill(BACKGROUND)
        self._draw_board()
        self._draw_panel()
        self._draw_debug_panel()

    def _board_center(self, row: int, col: int) -> Tuple[int, int]:
        return _square_center(row, col, flipped=self.board_flipped)

    def _draw_board(self) -> None:
        self._draw_rect(
            self.screen,
            WOOD,
            pygame.Rect(
                BOARD_LEFT - BOARD_FRAME_MARGIN,
                BOARD_TOP - BOARD_FRAME_MARGIN,
                BOARD_RIGHT - BOARD_LEFT + BOARD_FRAME_MARGIN * 2,
                BOARD_BOTTOM - BOARD_TOP + BOARD_FRAME_MARGIN * 2,
            ),
            border_radius=10,
        )
        for row in range(BOARD_HEIGHT):
            y = BOARD_TOP + row * CELL_SIZE
            self._draw_line(
                self.screen,
                WOOD_DARK,
                (BOARD_LEFT, y),
                (BOARD_RIGHT, y),
                2,
            )
        for col in range(BOARD_WIDTH):
            x = BOARD_LEFT + col * CELL_SIZE
            if col in (0, BOARD_WIDTH - 1):
                self._draw_line(
                    self.screen,
                    WOOD_DARK,
                    (x, BOARD_TOP),
                    (x, BOARD_BOTTOM),
                    2,
                )
            else:
                self._draw_line(
                    self.screen,
                    WOOD_DARK,
                    (x, BOARD_TOP),
                    (x, BOARD_TOP + 4 * CELL_SIZE),
                    2,
                )
                self._draw_line(
                    self.screen,
                    WOOD_DARK,
                    (x, BOARD_TOP + 5 * CELL_SIZE),
                    (x, BOARD_BOTTOM),
                    2,
                )
        for row_a, row_b in ((0, 2), (7, 9)):
            self._draw_line(
                self.screen,
                WOOD_DARK,
                self._board_center(row_a, 3),
                self._board_center(row_b, 5),
                2,
            )
            self._draw_line(
                self.screen,
                WOOD_DARK,
                self._board_center(row_a, 5),
                self._board_center(row_b, 3),
                2,
            )
        river_y = BOARD_TOP + 4 * CELL_SIZE + CELL_SIZE // 2
        river_labels = (
            (("汉界", BOARD_LEFT + 2 * CELL_SIZE), ("楚河", BOARD_LEFT + 6 * CELL_SIZE))
            if self.board_flipped
            else (
                ("楚河", BOARD_LEFT + 2 * CELL_SIZE),
                ("汉界", BOARD_LEFT + 6 * CELL_SIZE),
            )
        )
        for text, center_x in river_labels:
            spacing = 12
            widths = [self.river_font.size(character)[0] for character in text]
            x = center_x - (sum(widths) + spacing) // 2
            for character, width in zip(text, widths):
                glyph = self.river_font.render(character, True, WOOD_DARK)
                self._blit(
                    self.screen,
                    glyph,
                    (
                        x,
                        river_y - glyph.get_height() // 2,
                    ),
                )
                x += width + spacing

        animation_ms = pygame.time.get_ticks()
        self._refresh_capture_effects(animation_ms)
        self._refresh_landing_effects(animation_ms)
        self._refresh_replay_motion(animation_ms)
        self.effect_layer.fill((0, 0, 0, 0))
        replay_frame = self._replay_frame(animation_ms)
        display_position = (
            replay_frame[0].before_position
            if replay_frame is not None
            else self.position
        )
        self._sync_attention_marks(animation_ms, display_position)
        attention_marks = tuple(self.attention_marks.values())
        if replay_frame is None:
            self._draw_last_move_marker(self.effect_layer)
        self._draw_move_hints(self.effect_layer)
        self._draw_selection_shadow(self.effect_layer)
        self._draw_capture_ripple(self.effect_layer, animation_ms)
        if attention_marks:
            self._draw_attention_rings(
                self.effect_layer,
                animation_ms,
                attention_marks,
            )
        self._blit(self.screen, self.effect_layer, (0, 0))
        tremor_squares = set()
        selected_square = (
            self.selected[0] * BOARD_WIDTH + self.selected[1]
            if self.selected is not None
            else None
        )
        for mark in attention_marks:
            if (
                    self._attention_is_impacting(mark, animation_ms)
                and mark.square != selected_square
                and display_position.piece_at(mark.square)
                == mark.piece
            ):
                tremor_squares.add(mark.square)
        self._draw_pieces(animation_ms, tremor_squares)
        self._draw_replay_motion(animation_ms)
        if attention_marks:
            self._draw_attention_tremor_pieces(
                animation_ms,
                display_position,
                attention_marks,
            )
        self._draw_landing_effects(
            animation_ms,
            display_position,
        )
        self._draw_capture_residue(animation_ms)
        if attention_marks:
            self._draw_attention_chips(
                animation_ms,
                attention_marks,
            )
        self._draw_board_callout()

    def _sync_attention_marks(
        self,
        now_ms: int,
        display_position: Position,
    ) -> None:
        desired: Dict[int, int] = {}
        for move in self.selected_targets:
            piece = self.position.piece_at(move.to_square)
            if piece is not None:
                desired[move.to_square] = piece
        if display_position.is_in_check(display_position.side):
            king_color = display_position.side
            desired[display_position.king_square(king_color)] = (
                king_color * PIECES_PER_SIDE
            )

        updated: Dict[int, _AttentionMark] = {}
        for square, mark in self.attention_marks.items():
            if desired.get(square) == mark.piece:
                continue
            if mark.fade_started_ms is None:
                mark = mark._replace(fade_started_ms=now_ms)
            if now_ms - mark.fade_started_ms < ATTENTION_FADE_OUT_MS:
                updated[square] = mark

        for square, piece in desired.items():
            existing = self.attention_marks.get(square)
            if (
                existing is not None
                and existing.piece == piece
                and (
                    existing.fade_started_ms is None
                    or now_ms - existing.fade_started_ms
                    < ATTENTION_FADE_OUT_MS
                )
            ):
                updated[square] = existing._replace(
                    fade_started_ms=None
                )
            else:
                updated[square] = _AttentionMark(
                    square,
                    piece,
                    now_ms,
                    None,
                )
        self.attention_marks = updated

    def _attention_is_impacting(
        self,
        mark: _AttentionMark,
        now_ms: int,
    ) -> bool:
        elapsed = now_ms - mark.added_ms
        return (
            mark.fade_started_ms is None
            and ATTENTION_CONTRACT_MS
            <= elapsed
            < ATTENTION_CONTRACT_MS + ATTENTION_TREMOR_MS
        )

    def _attention_fade(
        self,
        mark: _AttentionMark,
        now_ms: int,
    ) -> float:
        if mark.fade_started_ms is None:
            return 1.0
        progress = min(
            1.0,
            max(0, now_ms - mark.fade_started_ms)
            / ATTENTION_FADE_OUT_MS,
        )
        return 1 - progress * progress * (3 - 2 * progress)

    def _build_attention_marker(self) -> pygame.Surface:
        size = ATTENTION_MARKER_SIZE * ATTENTION_MARKER_SUPERSAMPLE
        center = size // 2
        surface = self._new_surface((size, size), pygame.SRCALPHA)
        for radius, alpha in ((33, 12), (30, 24), (27, 42)):
            self._draw_circle(
                surface,
                HINT_RED + (alpha,),
                (center, center),
                radius * ATTENTION_MARKER_SUPERSAMPLE,
            )
        self._draw_circle(
            surface,
            HINT_RED + (135,),
            (center, center),
            (PIECE_RADIUS + 3) * ATTENTION_MARKER_SUPERSAMPLE,
            2 * ATTENTION_MARKER_SUPERSAMPLE,
        )
        return pygame.transform.smoothscale(
            surface,
            self._size_px(
                (ATTENTION_MARKER_SIZE, ATTENTION_MARKER_SIZE)
            ),
        )

    def _draw_attention_rings(
        self,
        layer: pygame.Surface,
        now_ms: int,
        marks: Sequence[_AttentionMark],
    ) -> None:
        board_rect = pygame.Rect(
            BOARD_LEFT - BOARD_FRAME_MARGIN,
            BOARD_TOP - BOARD_FRAME_MARGIN,
            BOARD_RIGHT - BOARD_LEFT + BOARD_FRAME_MARGIN * 2,
            BOARD_BOTTOM - BOARD_TOP + BOARD_FRAME_MARGIN * 2,
        )
        previous_clip = layer.get_clip()
        layer.set_clip(self._rect_px(board_rect))
        try:
            for mark in marks:
                fade = self._attention_fade(mark, now_ms)
                if fade <= 0:
                    continue
                elapsed = max(0, now_ms - mark.added_ms)
                contract = min(
                    1.0,
                    elapsed / ATTENTION_CONTRACT_MS,
                )
                eased = contract * contract * (3 - 2 * contract)
                scale = ATTENTION_CONTRACT_SCALE - (
                    ATTENTION_CONTRACT_SCALE - 1.0
                ) * eased
                marker_size = max(
                    1,
                    round(ATTENTION_MARKER_SIZE * scale),
                )
                marker = pygame.transform.smoothscale(
                    self.attention_marker,
                    (self._px(marker_size), self._px(marker_size)),
                )
                if fade < 1.0:
                    marker.set_alpha(round(255 * fade))
                row, col = divmod(mark.square, BOARD_WIDTH)
                center = self._board_center(row, col)
                self._blit_centered(
                    layer,
                    marker,
                    center,
                )
        finally:
            layer.set_clip(previous_clip)

    def _draw_attention_tremor_pieces(
        self,
        now_ms: int,
        display_position: Position,
        marks: Sequence[_AttentionMark],
    ) -> None:
        selected_square = (
            self.selected[0] * BOARD_WIDTH + self.selected[1]
            if self.selected is not None
            else None
        )
        for mark in marks:
            if (
                not self._attention_is_impacting(mark, now_ms)
                or mark.square == selected_square
                or display_position.piece_at(mark.square) != mark.piece
            ):
                continue
            elapsed = max(
                0,
                now_ms - mark.added_ms - ATTENTION_CONTRACT_MS,
            )
            progress = min(1.0, elapsed / ATTENTION_TREMOR_MS)
            press = math.sin(math.pi * min(1.0, progress * 1.40))
            shake = round(
                math.sin(elapsed / 13.0) * 1.7 * (1 - progress)
            )
            row, col = divmod(mark.square, BOARD_WIDTH)
            base_center = self._board_center(row, col)
            center = (
                base_center[0] + shake,
                base_center[1] + round(2.0 * press),
            )
            color = mark.piece // PIECES_PER_SIDE
            piece_type = mark.piece % PIECES_PER_SIDE
            sprite = self.piece_sprites[(color, piece_type, False)]
            scale = 1 - 0.055 * max(0.0, press)
            scaled_size = (
                max(1, round(sprite.get_width() * scale)),
                max(1, round(sprite.get_height() * scale)),
            )
            sprite = pygame.transform.smoothscale(sprite, scaled_size)
            self._blit_centered(
                self.screen,
                sprite,
                center,
            )

    def _draw_attention_chips(
        self,
        now_ms: int,
        marks: Sequence[_AttentionMark],
    ) -> None:
        board_rect = pygame.Rect(
            BOARD_LEFT - BOARD_FRAME_MARGIN,
            BOARD_TOP - BOARD_FRAME_MARGIN,
            BOARD_RIGHT - BOARD_LEFT + BOARD_FRAME_MARGIN * 2,
            BOARD_BOTTOM - BOARD_TOP + BOARD_FRAME_MARGIN * 2,
        )
        self.effect_layer.fill((0, 0, 0, 0))
        previous_clip = self.effect_layer.get_clip()
        self.effect_layer.set_clip(self._rect_px(board_rect))
        drew_any = False
        try:
            for mark in marks:
                elapsed = now_ms - mark.added_ms - ATTENTION_CONTRACT_MS
                if elapsed < 0 or elapsed >= 280:
                    continue
                fade = self._attention_fade(mark, now_ms)
                if fade <= 0:
                    continue
                row, col = divmod(mark.square, BOARD_WIDTH)
                center = self._board_center(row, col)
                for chip in EDGE_CHIPS[:5]:
                    local_elapsed = elapsed - chip.delay_ms
                    if (
                        local_elapsed <= 0
                        or local_elapsed >= chip.lifetime_ms
                    ):
                        continue
                    progress = local_elapsed / chip.lifetime_ms
                    eased = 1 - (1 - progress) ** 2
                    travel = (
                        PIECE_RADIUS - 1 + chip.distance * eased
                    )
                    x = center[0] + math.cos(chip.angle) * travel
                    y = (
                        center[1]
                        + math.sin(chip.angle) * travel
                        + 17 * progress * progress
                    )
                    alpha = round(
                        235 * (1 - progress) ** 1.15 * fade
                    )
                    if alpha <= 0:
                        continue
                    color = mark.piece // PIECES_PER_SIDE
                    if chip.ivory:
                        fill = (248, 232, 198)
                    elif color == RED:
                        fill = RED_COLOR
                    else:
                        fill = BLACK_COLOR
                    rotation = chip.angle + chip.spin * progress
                    half_length = max(
                        2.0,
                        chip.size * (1.45 - 0.25 * progress),
                    )
                    half_width = max(1.0, chip.size * 0.58)
                    axis_x = math.cos(rotation)
                    axis_y = math.sin(rotation)
                    side_x = -axis_y
                    side_y = axis_x
                    corners = [
                        (
                            round(
                                x
                                + axis_x * half_length * sign_length
                                + side_x * half_width * sign_width
                            ),
                            round(
                                y
                                + axis_y * half_length * sign_length
                                + side_y * half_width * sign_width
                            ),
                        )
                        for sign_length, sign_width in (
                            (1, 1),
                            (1, -1),
                            (-1, -1),
                            (-1, 1),
                        )
                    ]
                    self._draw_polygon(
                        self.effect_layer,
                        (49, 32, 22, round(alpha * 0.42)),
                        [(px + 1, py + 1) for px, py in corners],
                    )
                    self._draw_polygon(
                        self.effect_layer,
                        fill + (alpha,),
                        corners,
                    )
                    drew_any = True
        finally:
            self.effect_layer.set_clip(previous_clip)
        if drew_any:
            self._blit(self.screen, self.effect_layer, (0, 0))

    def _build_callout_surfaces(self) -> Dict[str, pygame.Surface]:
        surfaces: Dict[str, pygame.Surface] = {}
        padding = 22
        outline_offsets = (
            (-3, 0),
            (3, 0),
            (0, -3),
            (0, 3),
            (-2, -2),
            (2, -2),
            (-2, 2),
            (2, 2),
        )
        for text, style in CALLOUT_STYLES.items():
            font = _font_from_path(
                BRUSH_FONT_PATH,
                style.size,
                self.ui_scale,
            )
            glyph = font.render(text, True, style.fill)
            outline = font.render(text, True, style.outline)
            shadow = font.render(text, True, style.shadow)
            surface = self._new_surface(
                (
                    glyph.get_width() + padding * 2,
                    glyph.get_height() + padding * 2,
                ),
                pygame.SRCALPHA,
            )
            for offset in ((0, 7), (4, 5), (-4, 5)):
                shadow.set_alpha(76)
                self._blit(
                    surface,
                    shadow,
                    (padding + offset[0], padding + offset[1]),
                )
            for offset in outline_offsets:
                self._blit(
                    surface,
                    outline,
                    (padding + offset[0], padding + offset[1]),
                )
            self._blit(surface, glyph, (padding, padding))
            surfaces[text] = surface
        return surfaces

    def _draw_board_callout(
        self,
        now_ms: Optional[int] = None,
    ) -> None:
        callout = self.board_callout
        if callout is None:
            return
        now = pygame.time.get_ticks() if now_ms is None else now_ms
        if now < callout.started_ms:
            return
        elapsed = max(0, now - callout.started_ms)
        if (
            callout.duration_ms is not None
            and elapsed >= callout.duration_ms
        ):
            self.board_callout = None
            return

        style = CALLOUT_STYLES[callout.text]
        if elapsed < CALLOUT_FADE_IN_MS:
            progress = elapsed / CALLOUT_FADE_IN_MS
            alpha = progress * progress * (3 - 2 * progress)
            eased = 1 - (1 - progress) ** 3
            scale = style.start_scale - (style.start_scale - 1) * eased
            y_offset = round(-style.drop_px * (1 - eased))
        elif (
            callout.duration_ms is not None
            and elapsed > callout.duration_ms - CALLOUT_CHECK_FADE_OUT_MS
        ):
            remaining = callout.duration_ms - elapsed
            progress = max(
                0.0,
                remaining / CALLOUT_CHECK_FADE_OUT_MS,
            )
            alpha = progress * progress * (3 - 2 * progress)
            scale = 1.0
            y_offset = 0
        else:
            alpha = 1.0
            scale = 1.0
            y_offset = 0

        surface = self.callout_surfaces[callout.text]
        if scale != 1.0:
            size = (
                max(1, round(surface.get_width() * scale)),
                max(1, round(surface.get_height() * scale)),
            )
            surface = pygame.transform.smoothscale(surface, size)
        if alpha < 1.0:
            surface = surface.copy()
            surface.set_alpha(round(255 * alpha))
        center = (
            (BOARD_LEFT + BOARD_RIGHT) // 2,
            (BOARD_TOP + BOARD_BOTTOM) // 2 + y_offset,
        )
        self._blit_centered(
            self.screen,
            surface,
            center,
        )

    def _draw_last_move_marker(self, layer: pygame.Surface) -> None:
        if self.last_move is None:
            return

        to_row, to_col = divmod(self.last_move.to_square, BOARD_WIDTH)
        target = self._board_center(to_row, to_col)
        for radius, alpha in ((36, 18), (33, 30), (30, 48)):
            self._draw_circle(
                layer,
                HALO_WHITE + (alpha,),
                target,
                radius,
            )
        self._draw_circle(
            layer,
            HALO_WHITE + (190,),
            target,
            PIECE_RADIUS + 5,
            2,
        )

        from_row, from_col = divmod(self.last_move.from_square, BOARD_WIDTH)
        origin = self._board_center(from_row, from_col)
        self._draw_circle(
            layer,
            HALO_WHITE + (82,),
            origin,
            PIECE_RADIUS - 4,
            1,
        )
        star = (
            (origin[0], origin[1] - 7),
            (origin[0] + 2, origin[1] - 2),
            (origin[0] + 7, origin[1]),
            (origin[0] + 2, origin[1] + 2),
            (origin[0], origin[1] + 7),
            (origin[0] - 2, origin[1] + 2),
            (origin[0] - 7, origin[1]),
            (origin[0] - 2, origin[1] - 2),
        )
        self._draw_polygon(layer, HALO_WHITE + (220,), star)

    def _draw_move_hints(self, layer: pygame.Surface) -> None:
        for move in self.selected_targets:
            row, col = divmod(move.to_square, BOARD_WIDTH)
            target = self.position.piece_at(move.to_square)
            if target is None:
                self._draw_circle(
                    layer,
                    HINT_GREEN + (HINT_DOT_ALPHA,),
                    self._board_center(row, col),
                    HINT_DOT_RADIUS,
                )

    def _draw_selection_shadow(self, layer: pygame.Surface) -> None:
        if self.selected is None:
            return
        center = self._board_center(*self.selected)
        self._draw_ellipse(
            layer,
            (20, 10, 2, 48),
            pygame.Rect(
                center[0] - 22,
                center[1] + 10,
                44,
                16,
            ),
        )

    def _capture_geometry(
        self,
        effect: _CaptureEffect,
    ) -> Tuple[Tuple[int, int], float, float, float]:
        from_row, from_col = divmod(effect.from_square, BOARD_WIDTH)
        to_row, to_col = divmod(effect.to_square, BOARD_WIDTH)
        origin = self._board_center(from_row, from_col)
        target = self._board_center(to_row, to_col)
        dx = target[0] - origin[0]
        dy = target[1] - origin[1]
        distance = math.hypot(dx, dy)
        if distance == 0:
            return target, 0.0, 1.0, 0.0
        return target, dx / distance, dy / distance, math.atan2(dy, dx)

    def _capture_ink_color(self, effect: _CaptureEffect) -> Tuple[int, int, int]:
        captured_color = effect.captured_piece // PIECES_PER_SIDE
        return RED_COLOR if captured_color == RED else BLACK_COLOR

    def _draw_capture_ripple(
        self,
        layer: pygame.Surface,
        now_ms: int,
    ) -> None:
        for effect in self.capture_effects:
            if now_ms < effect.started_ms:
                continue
            elapsed = now_ms - effect.started_ms
            ripple_ms = min(290, effect.duration_ms)
            if elapsed >= ripple_ms:
                continue
            progress = elapsed / ripple_ms
            eased = 1 - (1 - progress) ** 2
            target, _, _, _ = self._capture_geometry(effect)
            ink = self._capture_ink_color(effect)
            alpha = round(120 * (1 - progress) ** 1.6)
            radius = round(PIECE_RADIUS + 22 * eased)
            self._draw_circle(
                layer,
                ink + (alpha,),
                (round(target[0]), round(target[1])),
                radius,
                3,
            )
            inner_alpha = round(58 * (1 - progress) ** 1.8)
            self._draw_circle(
                layer,
                ink + (inner_alpha,),
                (round(target[0]), round(target[1])),
                max(2, radius - 6),
                2,
            )
            if progress < 0.55:
                halo_progress = progress / 0.55
                halo_alpha = round(44 * (1 - halo_progress) ** 2)
                self._draw_circle(
                    layer,
                    ink + (halo_alpha,),
                    (round(target[0]), round(target[1])),
                    round(PIECE_RADIUS - 3 + 12 * eased),
                )

    def _draw_landing_effects(
        self,
        now_ms: int,
        display_position: Position,
    ) -> None:
        selected_square = (
            self.selected[0] * BOARD_WIDTH + self.selected[1]
            if self.selected is not None
            else None
        )
        for effect in self.landing_effects:
            if (
                effect.square == selected_square
                or now_ms < effect.started_ms
                or now_ms >= effect.started_ms + effect.duration_ms
                or display_position.piece_at(effect.square)
                != effect.piece
            ):
                continue
            elapsed = now_ms - effect.started_ms
            progress = min(1.0, elapsed / effect.duration_ms)
            impact = math.sin(math.pi * progress)
            row, col = divmod(effect.square, BOARD_WIDTH)
            target = self._board_center(row, col)
            color = effect.piece // PIECES_PER_SIDE
            piece_type = effect.piece % PIECES_PER_SIDE
            sprite = self.piece_sprites[(color, piece_type, False)]
            scale = 1 - 0.055 * impact
            scaled_size = (
                max(1, round(sprite.get_width() * scale)),
                max(1, round(sprite.get_height() * scale)),
            )
            sprite = pygame.transform.smoothscale(
                sprite,
                scaled_size,
            )
            center = (
                round(target[0]),
                round(target[1] + 2.0 * impact),
            )
            self._blit_centered(
                self.screen,
                sprite,
                center,
            )

    def _draw_capture_residue(self, now_ms: int) -> None:
        effects = [
            effect
            for effect in self.capture_effects
            if effect.started_ms <= now_ms
            and now_ms - effect.started_ms < effect.duration_ms
        ]
        if not effects:
            return
        self.effect_layer.fill((0, 0, 0, 0))
        for effect in effects:
            elapsed = now_ms - effect.started_ms
            target, direction_x, direction_y, base_angle = (
                self._capture_geometry(effect)
            )
            victim_progress = min(1.0, elapsed / 230)
            victim_eased = 1 - (1 - victim_progress) ** 3
            victim_alpha = round(255 * (1 - victim_progress ** 1.6))
            if victim_alpha > 0:
                victim_color = effect.captured_piece // PIECES_PER_SIDE
                victim_type = effect.captured_piece % PIECES_PER_SIDE
                victim_sprite = self.piece_sprites[
                    (victim_color, victim_type, False)
                ]
                victim_scale = 1 - 0.34 * victim_eased
                scaled_size = (
                    max(1, round(victim_sprite.get_width() * victim_scale)),
                    max(1, round(victim_sprite.get_height() * victim_scale)),
                )
                victim_sprite = pygame.transform.smoothscale(
                    victim_sprite,
                    scaled_size,
                )
                victim_sprite.set_alpha(victim_alpha)
                push = 28 * victim_eased
                victim_center = (
                    round(target[0] + direction_x * push),
                    round(target[1] + direction_y * push),
                )
                self._blit_centered(
                    self.effect_layer,
                    victim_sprite,
                    victim_center,
                )

            ink = self._capture_ink_color(effect)
            for fleck in effect.flecks:
                local_elapsed = elapsed - fleck.delay_ms
                if local_elapsed <= 0 or local_elapsed >= fleck.lifetime_ms:
                    continue
                progress = local_elapsed / fleck.lifetime_ms
                eased = 1 - (1 - progress) ** 3
                angle = base_angle + fleck.angle_offset
                travel = 12 + fleck.distance * eased
                x = (
                    target[0]
                    + math.cos(angle) * travel
                    + direction_x * 4 * eased
                )
                y = (
                    target[1]
                    + math.sin(angle) * travel * 0.88
                    + direction_y * 4 * eased
                    - 4 * progress
                )
                alpha = round(240 * (1 - progress) ** 1.35)
                if alpha <= 0:
                    continue
                radius = max(
                    1,
                    round(fleck.radius * (1 - 0.55 * progress)),
                )
                color = ink + (alpha,)
                point = (round(x), round(y))
                if fleck.stretched:
                    length = radius * 3 + 2
                    tail = (
                        round(x - math.cos(angle) * length),
                        round(y - math.sin(angle) * length),
                    )
                    self._draw_line(
                        self.effect_layer,
                        color,
                        tail,
                        point,
                        max(2, radius),
                    )
                    self._draw_circle(
                        self.effect_layer,
                        color,
                        point,
                        max(1, radius - 1),
                    )
                else:
                    self._draw_circle(
                        self.effect_layer,
                        color,
                        point,
                        radius,
                    )
        self._blit(self.screen, self.effect_layer, (0, 0))

    def _draw_replay_motion(self, now_ms: int) -> None:
        frame = self._replay_frame(now_ms)
        if frame is None:
            return
        step, progress = frame
        eased = progress * progress * (3 - 2 * progress)
        from_row, from_col = divmod(step.start_square, BOARD_WIDTH)
        to_row, to_col = divmod(step.end_square, BOARD_WIDTH)
        origin = self._board_center(from_row, from_col)
        target = self._board_center(to_row, to_col)
        lift = 2 * math.sin(math.pi * progress)
        center = (
            round(origin[0] + (target[0] - origin[0]) * eased),
            round(
                origin[1]
                + (target[1] - origin[1]) * eased
                - lift
            ),
        )
        color = step.moving_piece // PIECES_PER_SIDE
        piece_type = step.moving_piece % PIECES_PER_SIDE
        self._draw_piece(center, color, piece_type)

    def _draw_pieces(
        self,
        now_ms: int,
        tremor_squares: Optional[set] = None,
    ) -> None:
        selected_index = (
            self.selected[0] * BOARD_WIDTH + self.selected[1]
            if self.selected is not None
            else None
        )
        position = self.position
        replay_square = None
        frame = self._replay_frame(now_ms)
        if frame is not None:
            step, _ = frame
            position = step.before_position
            replay_square = step.start_square
        if tremor_squares is None:
            tremor_squares = set()

        active_landing_squares = {
            effect.square
            for effect in self.landing_effects
            if (
                effect.started_ms <= now_ms
                and now_ms - effect.started_ms < effect.duration_ms
                and effect.square != selected_index
                and position.piece_at(effect.square) == effect.piece
            )
        }

        for piece, mask in enumerate(position.pieces):
            color = piece // PIECES_PER_SIDE
            piece_type = piece % PIECES_PER_SIDE
            for square_index in iter_bits(mask):
                if (
                    square_index == selected_index
                    or square_index == replay_square
                    or square_index in tremor_squares
                    or square_index in active_landing_squares
                ):
                    continue
                row, col = divmod(square_index, BOARD_WIDTH)
                center = self._board_center(row, col)
                self._draw_piece(center, color, piece_type)

        if self.selected is not None:
            selected_index = self.selected[0] * BOARD_WIDTH + self.selected[1]
            piece = self.position.piece_at(selected_index)
            if piece is not None:
                color = piece // PIECES_PER_SIDE
                piece_type = piece % PIECES_PER_SIDE
                center = self._board_center(*self.selected)
                self._draw_piece(
                    (center[0], center[1] - 7),
                    color,
                    piece_type,
                    selected=True,
                )

    def _make_piece_sprite(
        self,
        label: str,
        piece_color: Tuple[int, int, int],
        scale: float,
    ) -> pygame.Surface:
        display_radius = round(PIECE_RADIUS * scale)
        display_size = (display_radius + PIECE_SPRITE_PADDING) * 2
        render_size = display_size * PIECE_SUPERSAMPLE
        render_radius = display_radius * PIECE_SUPERSAMPLE
        center = render_size // 2
        surface = self._new_surface(
            (render_size, render_size),
            pygame.SRCALPHA,
        )

        shadow_offset = round(3 * PIECE_SUPERSAMPLE)
        self._draw_circle(
            surface,
            (69, 44, 24, 105),
            (center + shadow_offset, center + shadow_offset + 2 * PIECE_SUPERSAMPLE),
            render_radius,
        )
        self._draw_circle(
            surface,
            (248, 234, 202),
            (center, center),
            render_radius,
        )
        self._draw_circle(
            surface,
            piece_color,
            (center, center),
            render_radius,
            max(4, round(3.2 * PIECE_SUPERSAMPLE)),
        )
        self._draw_circle(
            surface,
            (205, 174, 119),
            (center, center),
            round(render_radius * 0.88),
            max(2, round(1.4 * PIECE_SUPERSAMPLE)),
        )
        text = self.piece_highres_font.render(label, True, piece_color)
        self._blit_centered(
            surface,
            text,
            (center, center - PIECE_SUPERSAMPLE),
        )
        return pygame.transform.smoothscale(
            surface,
            self._size_px((display_size, display_size)),
        )

    def _build_piece_sprites(self) -> Dict[Tuple[int, int, bool], pygame.Surface]:
        sprites = {}
        for color in (RED, BLACK):
            labels = RED_PIECE_TEXT if color == RED else BLACK_PIECE_TEXT
            piece_color = RED_COLOR if color == RED else BLACK_COLOR
            for piece_type, label in enumerate(labels):
                sprites[(color, piece_type, False)] = self._make_piece_sprite(
                    label,
                    piece_color,
                    1.0,
                )
                sprites[(color, piece_type, True)] = self._make_piece_sprite(
                    label,
                    piece_color,
                    SELECTED_PIECE_SCALE,
                )
        return sprites

    def _draw_piece(
        self,
        center: Tuple[int, int],
        color: int,
        piece_type: int,
        selected: bool = False,
    ) -> None:
        sprite = self.piece_sprites[(color, piece_type, selected)]
        self._blit_centered(
            self.screen,
            sprite,
            center,
        )

    def _draw_panel(self) -> None:
        panel_rect = pygame.Rect(
            PANEL_LEFT - PANEL_MARGIN,
            PANEL_TOP,
            PANEL_RIGHT - PANEL_LEFT + PANEL_MARGIN,
            PANEL_BOTTOM - PANEL_TOP,
        )
        self._draw_rect(self.screen, PANEL, panel_rect, border_radius=12)
        self._draw_rect(
            self.screen,
            PANEL_BORDER,
            panel_rect,
            1,
            border_radius=12,
        )
        title = self.title_font.render("对弈信息", True, TEXT)
        self._blit(
            self.screen,
            title,
            title.get_rect(midleft=(PANEL_LEFT, HEADER_CENTER)),
        )
        self._draw_button(self.load_button, "载入")
        self._draw_button(
            self.flip_button,
            "翻转",
            selected=self.board_flipped,
        )
        self._draw_button(
            self.opening_book_button,
            "开局库",
            enabled=self.opening_book is not None,
            selected=self.opening_book_enabled,
        )
        self._draw_button(
            self.variation_button,
            "变化",
            selected=self.variation_enabled,
        )
        self._draw_sound_control()
        self._draw_seat_cards()
        visible_status = bool(
            self.status and not self.status.startswith("已载入")
        )
        if self.game_over or visible_status:
            prefix = (
                "终局"
                if self.game_over
                else (
                    None
                    if self.status.startswith("开局库")
                    else "异常"
                )
            )
            self._draw_status(INFO_ANALYSIS_TOP, prefix)
        else:
            pv_cn = self.engine_info.get("pv_cn", ())
            self._draw_main_variation(
                pv_cn,
                INFO_ANALYSIS_TOP,
                2,
                MAIN_VARIATION_MAX_MOVES,
            )
        self._draw_line(
            self.screen,
            PANEL_BORDER,
            (PANEL_LEFT, INFO_DIVIDER_Y),
            (PANEL_RIGHT - 16, INFO_DIVIDER_Y),
        )
        self._draw_history(INFO_HISTORY_TOP)
        self._draw_button(
            self.undo_button,
            "悔棋",
            enabled=bool(self.history),
        )
        self._draw_button(
            self.redo_button,
            "重走",
            enabled=bool(self.redo_stack),
        )
        self._draw_button(self.reset_button, "重开 (R)")
        self._draw_button(
            self.stop_button,
            "继续 (空格)" if self.paused else "暂停 (空格)",
            enabled=not self.game_over,
            selected=self.paused and not self.game_over,
        )

    def _draw_seat_cards(self) -> None:
        tick = pygame.time.get_ticks()
        for side, card in self.seat_cards.items():
            active = not self.game_over and self.position.side == side
            fill = PANEL_ELEVATED if active else SEAT_IDLE
            border = (
                RED_COLOR if side == RED else BLACK_COLOR
            ) if active else PANEL_BORDER
            self._draw_rect(self.screen, fill, card, border_radius=9)
            self._draw_rect(
                self.screen,
                border,
                card,
                3 if active else 1,
                border_radius=9,
            )
            side_color = RED_COLOR if side == RED else TEXT
            label = self.body_font.render(self._side_name(side), True, side_color)
            label_ink = label.get_bounding_rect()
            row1_center_y = (
                card.top + 8 + SEAT_BUTTON_HEIGHT / 2
            )
            label_top = round(row1_center_y - label_ink.centery)
            self._blit(
                self.screen,
                label,
                (card.left + 12, label_top),
            )
            if (
                active
                and self.side_is_computer[side]
                and self.awaiting_engine
            ):
                phase = (tick // 300) % 3
                for index in range(3):
                    dot_color = border if index == phase else PANEL_BORDER
                    self._draw_circle(
                        self.screen,
                        dot_color,
                        (card.left + 54 + index * 5, row1_center_y),
                        1.5,
                    )
            computer = self.side_is_computer[side]
            selected_mode = (
                self.side_evaluator[side] if computer else "human"
            )
            for mode, text in (
                ("human", "玩家"),
                ("baseline", "传统"),
                ("nnue", "网络"),
            ):
                self._draw_button(
                    self.seat_mode_buttons[side][mode],
                    text,
                    selected=selected_mode == mode,
                )
            for action, text in (("minus", "−"), ("plus", "+")):
                self._draw_button(
                    self.seat_depth_buttons[side][action],
                    text,
                    enabled=computer,
                )
            depth_label = self.small_font.render(
                "深度",
                True,
                MUTED if computer else (139, 135, 128),
            )
            depth_ink = depth_label.get_bounding_rect()
            row2_center_y = (
                card.top + 42 + SEAT_BUTTON_HEIGHT / 2
            )
            self._blit(
                self.screen,
                depth_label,
                (
                    card.left + 12,
                    round(row2_center_y - depth_ink.centery),
                ),
            )
            self._draw_value_box(
                self.seat_depth_value_boxes[side],
                str(self.search_depths[side]),
                enabled=computer,
                font=self.depth_number_font,
            )
            if computer:
                evaluation_center_y = (
                    card.top
                    + SEAT_EVALUATION_TOP
                    + SEAT_BUTTON_HEIGHT / 2
                )
                evaluation_label = self.small_font.render(
                    "评估",
                    True,
                    MUTED,
                )
                evaluation_ink = evaluation_label.get_bounding_rect()
                self._blit(
                    self.screen,
                    evaluation_label,
                    (
                        card.left + 12,
                        round(evaluation_center_y - evaluation_ink.centery),
                    ),
                )
                presentation = self._seat_score_display(side)
                if presentation is not None:
                    text, color = presentation
                    font = (
                        self.evaluation_text_font
                        if mate_distance(self.side_scores[side]) is not None
                        else self.depth_number_font
                    )
                    evaluation = font.render(text, True, color)
                    evaluation_ink = evaluation.get_bounding_rect()
                    self._blit(
                        self.screen,
                        evaluation,
                        (
                            self.seat_mode_buttons[side]["human"].left,
                            round(
                                evaluation_center_y
                                - evaluation_ink.centery
                            ),
                        ),
                    )

    def _draw_status(
        self,
        top: int,
        prefix: Optional[str],
    ) -> None:
        draw_ending = (
            self.game_over
            and self.rule_decision is not None
            and self.rule_decision.is_draw
        )
        color = RED_COLOR if self.game_over and not draw_ending else MUTED
        max_width = PANEL_RIGHT - 16 - PANEL_LEFT
        prefix_gap = 14
        prefix_font = self.small_font
        prefix_surface = (
            prefix_font.render(prefix, True, MUTED)
            if prefix is not None
            else None
        )
        reason_font = self.body_font
        text_surface = reason_font.render(self.status, True, color)
        required_width = text_surface.get_width()
        if prefix_surface is not None:
            required_width += prefix_surface.get_width() + prefix_gap
        if required_width > max_width:
            reason_font = self.small_font
            text_surface = reason_font.render(self.status, True, color)
        text_x = PANEL_LEFT
        if prefix_surface is not None:
            prefix_y = (
                top
                + reason_font.get_ascent()
                - prefix_font.get_ascent()
            )
            self._blit(
                self.screen,
                prefix_surface,
                (PANEL_LEFT, prefix_y),
            )
            text_x += prefix_surface.get_width() + prefix_gap
        self._blit(self.screen, text_surface, (text_x, top))

    def _red_score(self, score: int) -> int:
        return score if self.search_side == RED else -score

    def _seat_score_display(
        self,
        side: int,
    ) -> Optional[Tuple[str, Tuple[int, int, int]]]:
        score = self.side_scores[side]
        if score is None:
            return None
        plies = mate_distance(score)
        if plies is not None:
            if score > 0:
                return "胜 · {}着".format(plies), SCORE_RED_TEXT
            return "负 · {}着".format(plies), SCORE_BLACK_TEXT
        if score > 0:
            return "+{}".format(score), SCORE_RED_TEXT
        if score < 0:
            return str(score), SCORE_BLACK_TEXT
        return "0", MUTED

    def _layout_notation(
        self,
        moves: Sequence[ChineseMove],
        highlight_first: bool = False,
        font: Optional[_ScaledFont] = None,
    ) -> List[List[Tuple[int, ChineseMove, int]]]:
        available_width = PANEL_RIGHT - 16 - PANEL_LEFT
        font = self.body_font if font is None else font
        lines: List[List[Tuple[int, ChineseMove, int]]] = [[]]
        used_width = 0
        for index, move in enumerate(moves):
            token_width = font.size(move.text)[0]
            if highlight_first and index == 0:
                token_width += 12
            needed = token_width if not lines[-1] else 15 + token_width
            if lines[-1] and used_width + needed > available_width:
                lines.append([])
                used_width = 0
                needed = token_width
            lines[-1].append((index, move, token_width))
            used_width += needed
        return lines

    def _draw_main_variation(
        self,
        moves: Sequence[ChineseMove],
        top: int,
        max_lines: int,
        max_moves: int,
    ) -> int:
        self._blit(
            self.screen,
            self.small_font.render("推荐主变", True, MUTED),
            (PANEL_LEFT, top),
        )
        if not moves:
            return 0

        displayed_moves = moves[:max_moves]
        all_lines = self._layout_notation(
            displayed_moves,
            highlight_first=True,
            font=self.small_font,
        )
        visible_lines = [list(line) for line in all_lines[:max_lines]]

        for row, line in enumerate(visible_lines):
            x = PANEL_LEFT
            y = top + 31 + row * 29
            for index, move, token_width in line:
                surface = self.small_font.render(move.text, True, TEXT)
                text_width = surface.get_width()
                if index == 0:
                    foreground = (255, 255, 255)
                    highlighted = self.small_font.render(
                        move.text,
                        True,
                        foreground,
                    )
                    rect = pygame.Rect(
                        x,
                        y - 2,
                        token_width,
                        surface.get_height() + 4,
                    )
                    self._draw_rect(
                        self.screen,
                        HINT_GREEN,
                        rect,
                        border_radius=6,
                    )
                    self._blit(
                        self.screen,
                        highlighted,
                        (
                            x + (token_width - highlighted.get_width()) // 2,
                            y,
                        ),
                    )
                else:
                    color = PANEL_RED_TEXT if move.side == RED else TEXT
                    rendered = self.small_font.render(move.text, True, color)
                    self._blit(self.screen, rendered, (x, y))
                x += token_width + 15
        return len(visible_lines)

    def _current_round_number(self) -> int:
        move_count = len(self.history_notation)
        if self.game_over:
            return max(1, (move_count + 1) // 2)
        return move_count // 2 + 1

    def _draw_history(self, top: int) -> None:
        self._blit(
            self.screen,
            self.small_font.render("棋谱", True, MUTED),
            (PANEL_LEFT, top),
        )

        content_top = top + 24
        bottom_limit = self.undo_button.top - INFO_HISTORY_FOOTER_GAP
        available_height = max(
            HISTORY_ROW_HEIGHT,
            bottom_limit - content_top,
        )
        visible_rows = min(
            HISTORY_MAX_VISIBLE_ROWS,
            max(1, available_height // HISTORY_ROW_HEIGHT),
        )
        self.history_viewport = pygame.Rect(
            PANEL_LEFT,
            content_top,
            PANEL_RIGHT - 16 - PANEL_LEFT,
            visible_rows * HISTORY_ROW_HEIGHT,
        )
        self.history_visible_rows = visible_rows
        moves = self.history_notation
        round_count = (len(moves) + 1) // 2
        total_rows = (round_count + 1) // 2
        max_first = max(0, total_rows - visible_rows)
        if self.history_follow_latest:
            first_row = max_first
            self.history_first_row = first_row
        else:
            first_row = min(max_first, max(0, self.history_first_row))
            self.history_first_row = first_row
            if first_row == max_first:
                self.history_follow_latest = True

        browsing = not self.history_follow_latest and total_rows > visible_rows
        round_text = "当前 {} 回合".format(self._current_round_number())
        round_surface = self.small_font.render(round_text, True, MUTED)
        if browsing:
            self.history_latest_button = pygame.Rect(
                PANEL_RIGHT - 16 - 88,
                top - 3,
                88,
                25,
            )
            round_right = self.history_latest_button.left - 8
            self._draw_button(
                self.history_latest_button,
                "回到最新",
                selected=True,
            )
        else:
            self.history_latest_button = pygame.Rect(0, 0, 0, 0)
            round_right = PANEL_RIGHT - 16
        self._blit(
            self.screen,
            round_surface,
            (round_right - round_surface.get_width(), top),
        )

        if not moves:
            return

        inner_width = self.history_viewport.width
        block_gap = 8
        block_width = (inner_width - block_gap) // 2
        current_round = self._current_round_number()
        visible_end = min(total_rows, first_row + visible_rows)
        for display_row, row_index in enumerate(
            range(first_row, visible_end)
        ):
            y = content_top + display_row * HISTORY_ROW_HEIGHT
            for block in range(2):
                round_index = row_index * 2 + block
                if round_index >= round_count:
                    continue
                x = PANEL_LEFT + block * (block_width + block_gap)
                round_number = round_index + 1
                if round_number == current_round:
                    self._draw_rect(
                        self.screen,
                        PANEL_ELEVATED,
                        (x - 3, y - 1, block_width, HISTORY_ROW_HEIGHT),
                        border_radius=4,
                    )
                number_surface = self.small_font.render(
                    "{}.".format(round_number),
                    True,
                    MUTED,
                )
                self._blit(
                    self.screen,
                    number_surface,
                    (x, y + 1),
                )
                for ply, offset in ((0, 34), (1, 112)):
                    move_index = round_index * 2 + ply
                    if move_index >= len(moves):
                        continue
                    move = moves[move_index]
                    color = PANEL_RED_TEXT if ply == 0 else TEXT
                    surface = self.small_font.render(move.text, True, color)
                    self._blit(self.screen, surface, (x + offset, y + 1))

        if total_rows > visible_rows:
            track = pygame.Rect(
                PANEL_RIGHT - 11,
                content_top,
                3,
                visible_rows * HISTORY_ROW_HEIGHT - 2,
            )
            self._draw_rect(
                self.screen,
                PANEL_BORDER,
                track,
                border_radius=2,
            )
            thumb_height = max(
                24,
                round(track.height * visible_rows / total_rows),
            )
            travel = track.height - thumb_height
            thumb_top = track.top + round(
                travel * first_row / max(1, max_first)
            )
            self._draw_rect(
                self.screen,
                MUTED,
                (track.left, thumb_top, track.width, thumb_height),
                border_radius=2,
            )

    def _draw_label(self, label: str, value: str, top: int) -> None:
        label_surface = self.small_font.render(label, True, MUTED)
        value_surface = self.body_font.render(value, True, TEXT)
        self._blit(self.screen, label_surface, (PANEL_LEFT, top))
        self._blit(self.screen, value_surface, (PANEL_LEFT, top + 20))

    def _draw_button(
        self,
        rect: pygame.Rect,
        text: str,
        enabled: bool = True,
        selected: bool = False,
    ) -> None:
        if selected:
            fill, border, foreground = HINT_GREEN, (52, 96, 61), (255, 255, 255)
        else:
            fill = (178, 174, 166) if enabled else (201, 196, 188)
            border = (139, 135, 128) if enabled else (181, 176, 168)
            foreground = TEXT if enabled else (139, 135, 128)
        self._draw_rect(
            self.screen,
            fill,
            rect,
            border_radius=8,
        )
        self._draw_rect(
            self.screen,
            border,
            rect,
            2,
            border_radius=8,
        )
        surface = self.small_font.render(text, True, foreground)
        self._blit_centered(self.screen, surface, rect.center)

    def _draw_value_box(
        self,
        rect: pygame.Rect,
        value: str,
        enabled: bool = True,
        font: Optional[_ScaledFont] = None,
    ) -> int:
        self._draw_rect(
            self.screen,
            PANEL_ELEVATED,
            rect,
            border_radius=8,
        )
        self._draw_rect(
            self.screen,
            PANEL_BORDER,
            rect,
            1,
            border_radius=8,
        )
        font = self.control_number_font if font is None else font
        surface = font.render(
            value,
            True,
            TEXT if enabled else (139, 135, 128),
        )
        ink = surface.get_bounding_rect()
        position = (
            rect.centerx - ink.centerx,
            rect.centery - ink.centery,
        )
        self._blit(self.screen, surface, position)
        return position[1] + ink.bottom - 1

    def _draw_control_label(
        self,
        text: str,
        x: int,
        visible_bottom: int,
    ) -> None:
        surface = self.small_font.render(text, True, MUTED)
        ink = surface.get_bounding_rect()
        self._blit(
            self.screen,
            surface,
            (x, visible_bottom - (ink.bottom - 1)),
        )

    def _iteration_metrics(
        self,
        trace: Optional[SearchTrace],
    ) -> Tuple[List[Tuple[int, int, int, int, Optional[float]]], int, int]:
        rows: List[Tuple[int, int, int, int, Optional[float]]] = []
        previous_nodes = 0
        previous_time = 0
        if trace is None:
            return rows, previous_nodes, previous_time
        for line in trace.info_lines:
            info = _parse_info(line)
            cumulative_nodes = max(previous_nodes, int(info.get("nodes", 0)))
            cumulative_time = max(previous_time, int(info.get("time", 0)))
            layer_nodes = cumulative_nodes - previous_nodes
            layer_time = cumulative_time - previous_time
            speed = layer_nodes * 1000 / layer_time if layer_time else None
            rows.append(
                (
                    int(info.get("depth", 0)),
                    self._red_score(int(info.get("score", 0))),
                    layer_nodes,
                    layer_time,
                    speed,
                )
            )
            previous_nodes = cumulative_nodes
            previous_time = cumulative_time
        return rows, previous_nodes, previous_time

    def _visible_iteration_rows(
        self,
        rows: Sequence[Tuple[int, int, int, int, Optional[float]]],
    ) -> Sequence[Tuple[int, int, int, int, Optional[float]]]:
        return rows[-DEBUG_ITERATION_ROWS:]

    def _display_search_trace(self) -> Optional[SearchTrace]:
        if self.current_search_trace is not None:
            return self.current_search_trace
        if self.search_traces:
            return self.search_traces[-1]
        return None

    def _render_mixed_number_text(
        self,
        parts: Sequence[Tuple[str, bool]],
        color: Tuple[int, int, int],
    ) -> pygame.Surface:
        rendered = []
        for text, is_number in parts:
            font = self.number_font if is_number else self.small_font
            surface = font.render(text, True, color)
            y = self.small_font.get_ascent() - font.get_ascent()
            rendered.append((surface, y))
        width = sum(surface.get_width() for surface, _ in rendered)
        height = max(
            y + surface.get_height() for surface, y in rendered
        )
        result = self._new_surface((width, height), pygame.SRCALPHA)
        x = 0
        for surface, y in rendered:
            self._blit(result, surface, (x, y))
            x += surface.get_width()
        return result

    def _draw_debug_panel(self) -> None:
        panel_rect = pygame.Rect(
            DEBUG_PANEL_LEFT - PANEL_MARGIN,
            PANEL_TOP,
            DEBUG_PANEL_RIGHT - DEBUG_PANEL_LEFT + PANEL_MARGIN,
            PANEL_BOTTOM - PANEL_TOP,
        )
        self._draw_rect(self.screen, PANEL, panel_rect, border_radius=12)
        self._draw_rect(
            self.screen,
            PANEL_BORDER,
            panel_rect,
            1,
            border_radius=12,
        )
        title = self.title_font.render("搜索调试", True, TEXT)
        title_rect = title.get_rect(
            midleft=(DEBUG_PANEL_LEFT, HEADER_CENTER)
        )
        self._blit(self.screen, title, title_rect)
        if self.awaiting_engine and self._active_engine_side is not None:
            accent = (
                RED_COLOR
                if self._active_engine_side == RED
                else BLACK_COLOR
            )
            self._draw_circle(
                self.screen,
                accent,
                (title_rect.right + 12, title_rect.centery),
                4,
            )

        self._draw_button(self.time_minus_button, "−")
        time_value_bottom = self._draw_value_box(
            self.time_value_box,
            str(self.time_limit),
            font=self.depth_number_font,
        )
        self._draw_button(self.time_plus_button, "+")
        self._draw_control_label(
            "公共限时",
            self.time_label_x,
            time_value_bottom,
        )
        control_center_y = self.time_minus_button.centery
        red_label = self.small_font.render("红方", True, RED_COLOR)
        red_value = self.number_font.render(
            self._format_elapsed_time(
                self._current_side_time(RED)
            ),
            True,
            RED_COLOR,
        )
        black_label = self.small_font.render("黑方", True, TEXT)
        black_value = self.number_font.render(
            self._format_elapsed_time(
                self._current_side_time(BLACK)
            ),
            True,
            TEXT,
        )
        black_value_x = self.black_time_right_x - black_value.get_width()
        black_label_x = black_value_x - 4 - black_label.get_width()
        red_value_x = (
            black_label_x
            - self.red_black_time_gap
            - red_value.get_width()
        )
        red_label_x = red_value_x - 4 - red_label.get_width()
        for label, label_x, value, value_x in (
            (red_label, red_label_x, red_value, red_value_x),
            (black_label, black_label_x, black_value, black_value_x),
        ):
            label_ink = label.get_bounding_rect()
            self._blit(
                self.screen,
                label,
                (
                    label_x,
                    round(control_center_y - label_ink.centery),
                ),
            )
            value_ink = value.get_bounding_rect()
            self._blit(
                self.screen,
                value,
                (
                    value_x,
                    round(control_center_y - value_ink.centery),
                ),
            )
        self._draw_button(
            self.copy_diagnostics_button,
            self.copy_button_text,
        )

        self._draw_line(
            self.screen,
            PANEL_BORDER,
            (DEBUG_PANEL_LEFT, 158),
            (DEBUG_PANEL_RIGHT - 16, 158),
        )
        self._blit(
            self.screen,
            self.small_font.render("逐层结果", True, MUTED),
            (DEBUG_PANEL_LEFT, 174),
        )
        columns = (
            ("层数", 0, 32, True),
            ("红方分", 42, 52, True),
            ("本层节点", 100, 108, True),
            ("用时/秒", 224, 55, True),
            ("本层节点/秒", 284, 92, True),
        )
        table_top = DEBUG_TABLE_TOP
        row_height = DEBUG_ROW_HEIGHT
        for label, offset, width, right_aligned in columns:
            surface = self.small_font.render(label, True, MUTED)
            x = DEBUG_PANEL_LEFT + offset
            if right_aligned:
                x += width - surface.get_width()
            self._blit(self.screen, surface, (x, table_top))
        self._draw_line(
            self.screen,
            PANEL_BORDER,
            (DEBUG_PANEL_LEFT, table_top + 22),
            (DEBUG_PANEL_RIGHT - 16, table_top + 22),
        )

        trace = self._display_search_trace()
        all_rows, total_nodes, total_time = self._iteration_metrics(trace)
        rows = self._visible_iteration_rows(all_rows)
        if rows:
            latest_row = len(rows) - 1
            self._draw_rect(
                self.screen,
                PANEL_ELEVATED,
                (
                    DEBUG_PANEL_LEFT - 4,
                    table_top + 27 + latest_row * row_height,
                    DEBUG_PANEL_RIGHT - DEBUG_PANEL_LEFT - 8,
                    row_height - 3,
                ),
                border_radius=4,
            )
        for row_index, (
            depth,
            red_score,
            layer_nodes,
            layer_time,
            speed,
        ) in enumerate(rows):
            if abs(red_score) >= MATE_SCORE - 1000:
                score_text = "红胜" if red_score > 0 else "黑胜"
            elif red_score > 0:
                score_text = "+{}".format(red_score)
            else:
                score_text = str(red_score)
            values = (
                str(depth),
                score_text,
                format(layer_nodes, ","),
                "{:.3f}".format(layer_time / 1000),
                "—" if speed is None else format(int(round(speed)), ","),
            )
            for value, column in zip(values, columns):
                _, offset, width, right_aligned = column
                use_number_font = value not in (
                    "红胜",
                    "黑胜",
                    "—",
                )
                font = self.number_font if use_number_font else self.small_font
                surface = font.render(value, True, TEXT)
                x = DEBUG_PANEL_LEFT + offset
                if right_aligned:
                    x += width - surface.get_width()
                y = table_top + 30 + row_index * row_height
                if use_number_font:
                    y += (
                        self.small_font.get_ascent()
                        - self.number_font.get_ascent()
                    )
                self._blit(
                    self.screen,
                    surface,
                    (x, y),
                )
        if all_rows:
            self._draw_line(
                self.screen,
                PANEL_BORDER,
                (DEBUG_PANEL_LEFT, DEBUG_SUMMARY_SEPARATOR_Y),
                (DEBUG_PANEL_RIGHT - 16, DEBUG_SUMMARY_SEPARATOR_Y),
            )
            self._blit(
                self.screen,
                self.small_font.render("合计", True, MUTED),
                (DEBUG_PANEL_LEFT, DEBUG_SUMMARY_LABEL_Y),
            )
            summary_parts = [
                (format(total_nodes, ","), True),
                (" 节点 · ", False),
                ("{:.3f}".format(total_time / 1000), True),
                (" 秒", False),
            ]
            if total_time:
                summary_parts.extend(
                    (
                        (" · 约 ", False),
                        (
                            format(
                                int(round(total_nodes * 1000 / total_time)),
                                ",",
                            ),
                            True,
                        ),
                        (" 节点/秒", False),
                    )
                )
            self._blit(
                self.screen,
                self._render_mixed_number_text(summary_parts, TEXT),
                (DEBUG_PANEL_LEFT, DEBUG_SUMMARY_TEXT_Y),
            )

    def _draw_sound_control(self) -> None:
        self._draw_button(
            self.sound_classic_button,
            "原版",
            selected=self.sound_style == "classic",
        )
        self._draw_button(
            self.sound_wood_button,
            "木质",
            selected=self.sound_style == "wood",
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
