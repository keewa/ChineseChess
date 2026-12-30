from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import pygame

from chinese_chess.match.diagnostics import SearchTrace
from chinese_chess.core.layout import BLACK, RED
from ..search import MATE_SCORE
from .drawing import Drawing
from .score_display import TERMINAL_LABELS
from .workspace import PANEL_HEIGHT

TERMINAL_SCORE_LABELS = frozenset(TERMINAL_LABELS.values()) | frozenset(
    ("红胜", "黑胜")
)

PANEL_MARGIN = 20
PANEL_TOP = 0
DEBUG_PANEL_LEFT = PANEL_MARGIN
DEBUG_PANEL_TOP = 0
PANEL_WIDTH = 432
DEBUG_PANEL_RIGHT = PANEL_WIDTH
PANEL_BOTTOM = PANEL_HEIGHT
PANEL = (216, 210, 200)
PANEL_ELEVATED = (232, 226, 215)
PANEL_BORDER = (179, 173, 164)
TEXT = (37, 38, 42)
MUTED = (92, 88, 82)
RED_COLOR = (184, 45, 43)
BLACK_COLOR = (37, 38, 42)
HINT_GREEN = (76, 133, 89)
CONTROL_TOP = 32
CONTROL_HEIGHT = 34
HEADER_CENTER = CONTROL_TOP + CONTROL_HEIGHT // 2
DEPTH_BUTTON_WIDTH = 30
DEPTH_CONTROL_GAP = 6
TIME_VALUE_WIDTH = 42
DEBUG_ITERATION_ROWS = 12
DEBUG_TABLE_TOP = 181
DEBUG_ROW_HEIGHT = 26
DEBUG_NUMBER_FONT_SIZE = 15
DEBUG_CONTROL_NUMBER_FONT_SIZE = 24
DEPTH_NUMBER_FONT_SIZE = 18
DEBUG_SUMMARY_SEPARATOR_Y = 544
DEBUG_SUMMARY_TITLE_Y = 560
DEBUG_SUMMARY_TABLE_TOP = 584
DEBUG_SUMMARY_ROWS_TOP = 616
DEBUG_SUMMARY_ROW_HEIGHT = 32
DEBUG_SUMMARY_VISIBLE_ROWS = 4


@dataclass(frozen=True)
class DebugPanelState:
    current_search_trace: Optional[SearchTrace]
    search_traces: Sequence[SearchTrace]
    _active_engine_side: Optional[int]
    awaiting_engine: bool
    time_limit: int
    red_time: float
    black_time: float
    copy_button_text: str
    search_side: int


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
    if "terminal" in parts:
        index = parts.index("terminal")
        if index + 1 < len(parts):
            info["terminal"] = parts[index + 1]
    if "pv" in parts:
        info["pv"] = parts[parts.index("pv") + 1 :]
    return info


class DebugPanel:
    def __init__(self, drawing: Drawing) -> None:
        self.drawing = drawing
        self.state: Optional[DebugPanelState] = None
        self.time_label_x = DEBUG_PANEL_LEFT
        self.time_minus_button = pygame.Rect(DEBUG_PANEL_LEFT + 68, 89, DEPTH_BUTTON_WIDTH, CONTROL_HEIGHT)
        self.time_value_box = pygame.Rect(self.time_minus_button.right + DEPTH_CONTROL_GAP, 89, TIME_VALUE_WIDTH, CONTROL_HEIGHT)
        self.time_plus_button = pygame.Rect(self.time_value_box.right + DEPTH_CONTROL_GAP, 89, DEPTH_BUTTON_WIDTH, CONTROL_HEIGHT)
        self.black_time_right_x = DEBUG_PANEL_RIGHT - 16
        self.red_black_time_gap = 14
        self.copy_diagnostics_button = pygame.Rect(DEBUG_PANEL_RIGHT - 16 - 112, CONTROL_TOP, 112, CONTROL_HEIGHT)
        self.summary_follow_latest = True
        self.summary_first_row = 0
        self.summary_visible_rows = DEBUG_SUMMARY_VISIBLE_ROWS
        self.summary_total_rows = 0
        self.summary_viewport = pygame.Rect(
            DEBUG_PANEL_LEFT,
            DEBUG_SUMMARY_ROWS_TOP,
            DEBUG_PANEL_RIGHT - 16 - DEBUG_PANEL_LEFT,
            DEBUG_SUMMARY_VISIBLE_ROWS * DEBUG_SUMMARY_ROW_HEIGHT,
        )
        self.update_drawing(drawing)

    def update_drawing(self, drawing: Drawing) -> None:
        self.drawing = drawing
        self.surface = drawing.new_surface((PANEL_WIDTH, PANEL_HEIGHT))
        self.title_font = drawing.font(26, bold=True)
        self.small_font = drawing.font(16)
        self.number_font = drawing.tabular_font(DEBUG_NUMBER_FONT_SIZE)
        self.control_number_font = drawing.tabular_font(DEBUG_CONTROL_NUMBER_FONT_SIZE)
        self.depth_number_font = drawing.tabular_font(DEPTH_NUMBER_FONT_SIZE)

    def __getattr__(self, name: str) -> object:
        state = self.__dict__.get('state')
        if state is not None and hasattr(state, name):
            return getattr(state, name)
        raise AttributeError(name)

    @property
    def screen(self) -> pygame.Surface:
        return self.surface

    def present(self, state: DebugPanelState) -> None:
        self.state = state

    def _current_side_time(self, side: int) -> float:
        return self.red_time if side == RED else self.black_time

    def _px(self, value: float) -> int:
        return self.drawing.px(value)

    def _rect_px(self, rect: pygame.Rect) -> pygame.Rect:
        return self.drawing.rect_px(rect)

    def _new_surface(self, size: Sequence[float], flags: int = 0) -> pygame.Surface:
        return self.drawing.new_surface(size, flags)

    def _blit(self, surface: pygame.Surface, source: object, destination: object) -> None:
        self.drawing.blit(surface, source, destination)

    def _blit_centered(self, surface: pygame.Surface, source: object, center: Sequence[float]) -> None:
        self.drawing.blit_centered(surface, source, center)

    def _draw_rect(self, surface: pygame.Surface, color: object, rect: object, width: int = 0, border_radius: int = 0) -> None:
        self.drawing.rect(surface, color, rect, width, border_radius)

    def _draw_line(self, surface: pygame.Surface, color: object, start: Sequence[float], end: Sequence[float], width: int = 1) -> None:
        self.drawing.line(surface, color, start, end, width)

    def _draw_circle(self, surface: pygame.Surface, color: object, center: Sequence[float], radius: float, width: int = 0) -> None:
        self.drawing.circle(surface, color, center, radius, width)

    @staticmethod
    def _format_elapsed_time(seconds: float) -> str:
        total = int(max(0.0, seconds))
        hours, remainder = divmod(total, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return "{}:{:02d}:{:02d}".format(hours, minutes, seconds)
        return "{:02d}:{:02d}".format(minutes, seconds)

    def _red_score(self, score: int) -> int:
        return score if self.search_side == RED else -score

    def command_at(self, point: Tuple[int, int]) -> Optional[str]:
        if self.copy_diagnostics_button.collidepoint(point):
            return 'copy_diagnostics'
        if self.time_minus_button.collidepoint(point):
            return 'time_minus'
        if self.time_plus_button.collidepoint(point):
            return 'time_plus'
        return None

    def scroll_summary(self, pages: int) -> None:
        visible = max(1, self.summary_visible_rows)
        max_first = max(0, self.summary_total_rows - visible)
        first = max_first if self.summary_follow_latest else self.summary_first_row
        first = max(0, min(max_first, first + pages * visible))
        self.summary_first_row = first
        self.summary_follow_latest = first == max_first

    def summary_can_scroll(self) -> bool:
        return self.summary_total_rows > self.summary_visible_rows

    def draw(self, state: DebugPanelState) -> None:
        self.present(state)
        self.surface.fill(PANEL)
        self._draw_debug_panel()

    def _iteration_metrics(
        self,
        trace: Optional[SearchTrace],
    ) -> Tuple[
        List[Tuple[int, int, int, int, Optional[float], Optional[str]]],
        int,
        int,
    ]:
        rows: List[
            Tuple[int, int, int, int, Optional[float], Optional[str]]
        ] = []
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
                    info.get("terminal"),
                )
            )
            previous_nodes = cumulative_nodes
            previous_time = cumulative_time
        return rows, previous_nodes, previous_time

    def _visible_iteration_rows(
        self,
        rows: Sequence[Tuple[int, int, int, int, Optional[float], Optional[str]]],
    ) -> Sequence[Tuple[int, int, int, int, Optional[float], Optional[str]]]:
        return rows[-DEBUG_ITERATION_ROWS:]

    def _display_search_trace(self) -> Optional[SearchTrace]:
        if self.current_search_trace is not None:
            return self.current_search_trace
        if self.search_traces:
            return self.search_traces[-1]
        return None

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

    def _draw_debug_panel(self) -> None:
        panel_rect = pygame.Rect(
            DEBUG_PANEL_LEFT - PANEL_MARGIN,
            PANEL_TOP,
            DEBUG_PANEL_RIGHT - DEBUG_PANEL_LEFT + PANEL_MARGIN,
            PANEL_BOTTOM - PANEL_TOP,
        )
        self._draw_rect(self.screen, PANEL, panel_rect)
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
            (DEBUG_PANEL_LEFT, 137),
            (DEBUG_PANEL_RIGHT - 16, 137),
        )
        self._blit(
            self.screen,
            self.small_font.render("逐层结果", True, MUTED),
            (DEBUG_PANEL_LEFT, 153),
        )
        columns = (
            ("层数", 0, 32, True),
            ("红方分", 43, 48, True),
            ("本层节点", 102, 120, True),
            ("用时/秒", 233, 56, True),
            ("本层节点/秒", 300, 96, True),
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
        all_rows, _, _ = self._iteration_metrics(trace)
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
            terminal,
        ) in enumerate(rows):
            if abs(red_score) >= MATE_SCORE - 1000:
                score_text = TERMINAL_LABELS.get(
                    str(terminal or ""),
                    "红胜" if red_score > 0 else "黑胜",
                )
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
                use_number_font = (
                    value not in TERMINAL_SCORE_LABELS and value != "—"
                )
                font = self.number_font if use_number_font else self.small_font
                color = (
                    RED_COLOR if red_score > 0 else BLACK_COLOR
                ) if value in TERMINAL_SCORE_LABELS else TEXT
                surface = font.render(value, True, color)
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
        self._draw_search_summaries()

    def _draw_search_summaries(self) -> None:
        self._draw_line(
            self.screen,
            PANEL_BORDER,
            (DEBUG_PANEL_LEFT, DEBUG_SUMMARY_SEPARATOR_Y),
            (DEBUG_PANEL_RIGHT - 16, DEBUG_SUMMARY_SEPARATOR_Y),
        )
        self._blit(
            self.screen,
            self.small_font.render("整手汇总", True, MUTED),
            (DEBUG_PANEL_LEFT, DEBUG_SUMMARY_TITLE_Y),
        )
        columns = (
            ("回合", 0, 32, True),
            ("红方分", 41, 48, True),
            ("整手节点", 98, 128, True),
            ("用时/秒", 235, 56, True),
            ("整手节点/秒", 300, 96, True),
        )
        for label, offset, width, right_aligned in columns:
            surface = self.small_font.render(label, True, MUTED)
            x = DEBUG_PANEL_LEFT + offset
            if right_aligned:
                x += width - surface.get_width()
            self._blit(
                self.screen,
                surface,
                (x, DEBUG_SUMMARY_TABLE_TOP),
            )
        self._draw_line(
            self.screen,
            PANEL_BORDER,
            (
                DEBUG_PANEL_LEFT,
                DEBUG_SUMMARY_TABLE_TOP + 24,
            ),
            (
                DEBUG_PANEL_RIGHT - 16,
                DEBUG_SUMMARY_TABLE_TOP + 24,
            ),
        )

        traces = list(self.search_traces)
        if self.current_search_trace is not None:
            traces.append(self.current_search_trace)
        previous_total = self.summary_total_rows
        self.summary_total_rows = len(traces)
        if not traces or self.summary_total_rows < previous_total:
            self.summary_first_row = 0
            self.summary_follow_latest = True
        visible = self.summary_visible_rows
        max_first = max(0, len(traces) - visible)
        if self.summary_follow_latest:
            self.summary_first_row = max_first
        else:
            self.summary_first_row = max(
                0,
                min(max_first, self.summary_first_row),
            )
        visible_traces = traces[
            self.summary_first_row:self.summary_first_row + visible
        ]
        for row_index, trace in enumerate(visible_traces):
            row_top = (
                DEBUG_SUMMARY_ROWS_TOP
                + row_index * DEBUG_SUMMARY_ROW_HEIGHT
            )
            global_index = self.summary_first_row + row_index
            if global_index == len(traces) - 1:
                self._draw_rect(
                    self.screen,
                    PANEL_ELEVATED,
                    (
                        DEBUG_PANEL_LEFT - 4,
                        row_top,
                        DEBUG_PANEL_RIGHT - DEBUG_PANEL_LEFT - 8,
                        DEBUG_SUMMARY_ROW_HEIGHT - 3,
                    ),
                    border_radius=4,
                )
            _, total_nodes, total_time = self._iteration_metrics(trace)
            has_numbers = bool(trace.info_lines)
            if has_numbers:
                last_info = _parse_info(trace.info_lines[-1])
                raw_score = int(last_info.get("score", 0))
                red_score = raw_score if trace.side == RED else -raw_score
                if abs(red_score) >= MATE_SCORE - 1000:
                    score_text = TERMINAL_LABELS.get(
                        str(last_info.get("terminal") or ""),
                        "红胜" if red_score > 0 else "黑胜",
                    )
                elif red_score > 0:
                    score_text = "+{}".format(red_score)
                else:
                    score_text = str(red_score)
            else:
                score_text = "—"
            values = (
                str(len(trace.history_prefix) // 2 + 1),
                score_text,
                format(total_nodes, ",") if has_numbers else "—",
                (
                    "{:.3f}".format(total_time / 1000)
                    if has_numbers
                    else "—"
                ),
                (
                    format(
                        int(round(total_nodes * 1000 / total_time)),
                        ",",
                    )
                    if has_numbers and total_time
                    else "—"
                ),
            )
            for value, column in zip(values, columns):
                _, offset, width, right_aligned = column
                font = (
                    self.small_font
                    if value in TERMINAL_SCORE_LABELS
                    else self.number_font
                )
                color = RED_COLOR if trace.side == RED else BLACK_COLOR
                surface = font.render(value, True, color)
                x = DEBUG_PANEL_LEFT + offset
                if right_aligned:
                    x += width - surface.get_width()
                y = row_top + 7
                self._blit(self.screen, surface, (x, y))
        if len(traces) > visible:
            track = pygame.Rect(
                DEBUG_PANEL_RIGHT - 8,
                DEBUG_SUMMARY_ROWS_TOP + 8,
                8,
                visible * DEBUG_SUMMARY_ROW_HEIGHT - 16,
            )
            self._draw_rect(
                self.screen,
                (218, 209, 193),
                track,
                border_radius=4,
            )
            thumb_height = max(
                32,
                round(track.height * visible / len(traces)),
            )
            max_first = len(traces) - visible
            thumb_top = track.top + round(
                (track.height - thumb_height)
                * self.summary_first_row
                / max_first
            )
            self._draw_rect(
                self.screen,
                (146, 133, 112),
                pygame.Rect(
                    track.left,
                    thumb_top,
                    track.width,
                    thumb_height,
                ),
                border_radius=4,
            )

