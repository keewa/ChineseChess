from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import pygame

from chinese_chess.core.layout import BLACK, BOARD_WIDTH, RED
from chinese_chess.core.notation import ChineseMove
from chinese_chess.core.position import Position
from chinese_chess.core.rules import RuleDecision
from .controls import draw_button, draw_value_box
from .drawing import Drawing
from .score_display import SCORE_BLACK_TEXT, SCORE_RED_TEXT, ScoreDisplay
from .workspace import PANEL_HEIGHT

PANEL_MARGIN = 20
PANEL_LEFT = PANEL_MARGIN
PANEL_TOP = 0
PANEL_WIDTH = 528
PANEL_RIGHT = PANEL_WIDTH
PANEL_BOTTOM = PANEL_HEIGHT
CONTROL_RIGHT = PANEL_RIGHT - 16
CONTROL_TOP = 32
CONTROL_HEIGHT = 34
HEADER_CENTER = CONTROL_TOP + CONTROL_HEIGHT // 2
TOGGLE_SEGMENT_WIDTH = 42
TOGGLE_SEGMENT_GAP = 2
SEAT_TOP = 80
SEAT_HEIGHT = 136
SEAT_GAP = 8
SEAT_CONTROL_LEFT = 64
SEAT_CONTROL_HEIGHT = 24
SEAT_CONTROL_GAP = 8
SEAT_ROW_TOP = 8
SEAT_ROW_STEP = 32
SEAT_EVALUATION_TOP = 104
HISTORY_ROW_HEIGHT = 24
HISTORY_MAX_VISIBLE_ROWS = 16
INFO_DIVIDER_Y = 328
INFO_HISTORY_TOP = 336
INFO_ANALYSIS_TOP = SEAT_TOP + SEAT_HEIGHT + 16
INFO_FOOTER_BOTTOM_MARGIN = 64
INFO_HISTORY_FOOTER_GAP = 8
MAIN_VARIATION_MAX_MOVES = 12
PANEL = (216, 210, 200)
PANEL_ELEVATED = (232, 226, 215)
PANEL_BORDER = (179, 173, 164)
SEAT_IDLE = (222, 217, 208)
TEXT = (37, 38, 42)
MUTED = (92, 88, 82)
RED_COLOR = (184, 45, 43)
BLACK_COLOR = (37, 38, 42)
PANEL_RED_TEXT = SCORE_RED_TEXT
HINT_GREEN = (76, 133, 89)


@dataclass(frozen=True)
class InfoPanelState:
    position: Position
    awaiting_engine: bool
    board_flipped: bool
    engine_info: Mapping[str, object]
    game_over: bool
    history: Sequence[str]
    history_notation: Sequence[ChineseMove]
    opening_book: object
    opening_book_enabled: bool
    paused: bool
    redo_stack: Sequence[object]
    rule_decision: Optional[RuleDecision]
    search_depths: Mapping[int, int]
    search_threads: Mapping[int, int]
    search_side: int
    side_evaluator: Mapping[int, str]
    side_is_computer: Mapping[int, bool]
    side_scores: Mapping[int, Optional[int]]
    side_terminals: Mapping[int, Optional[str]]
    side_resolutions: Mapping[int, Optional[str]]
    sound_style: str
    status: str
    variation_enabled: bool


class InfoPanel:
    def __init__(self, drawing: Drawing) -> None:
        self.drawing = drawing
        self.state: Optional[InfoPanelState] = None
        self.history_follow_latest = True
        self.history_first_row = 0
        self.history_visible_rows = 1
        self.history_viewport = pygame.Rect(0, 0, 0, 0)
        self.history_latest_button = pygame.Rect(0, 0, 0, 0)
        self.sound_wood_button = pygame.Rect(CONTROL_RIGHT - TOGGLE_SEGMENT_WIDTH, CONTROL_TOP, TOGGLE_SEGMENT_WIDTH, CONTROL_HEIGHT)
        self.sound_classic_button = pygame.Rect(self.sound_wood_button.left - TOGGLE_SEGMENT_GAP - TOGGLE_SEGMENT_WIDTH, CONTROL_TOP, TOGGLE_SEGMENT_WIDTH, CONTROL_HEIGHT)
        button_top = PANEL_BOTTOM - INFO_FOOTER_BOTTOM_MARGIN
        footer_button_width = 96
        inner_width = PANEL_RIGHT - 16 - PANEL_LEFT
        footer_button_gap = (inner_width - footer_button_width * 4) / 3
        footer_lefts = [PANEL_LEFT + round(i * (footer_button_width + footer_button_gap)) for i in range(4)]
        self.undo_button = pygame.Rect(footer_lefts[0], button_top, footer_button_width, 42)
        self.redo_button = pygame.Rect(footer_lefts[1], button_top, footer_button_width, 42)
        self.reset_button = pygame.Rect(footer_lefts[2], button_top, footer_button_width, 42)
        self.stop_button = pygame.Rect(footer_lefts[3], button_top, footer_button_width, 42)
        self.load_button = pygame.Rect(PANEL_LEFT + 132, CONTROL_TOP, 62, CONTROL_HEIGHT)
        self.flip_button = pygame.Rect(self.load_button.right + 4, CONTROL_TOP, 62, CONTROL_HEIGHT)
        self.opening_book_button = pygame.Rect(self.flip_button.right + 4, CONTROL_TOP, 62, CONTROL_HEIGHT)
        self.variation_button = pygame.Rect(self.opening_book_button.right + 4, CONTROL_TOP, 44, CONTROL_HEIGHT)
        seat_width = (inner_width - SEAT_GAP) // 2
        self.seat_cards = {RED: pygame.Rect(PANEL_LEFT, SEAT_TOP, seat_width, SEAT_HEIGHT), BLACK: pygame.Rect(PANEL_LEFT + seat_width + SEAT_GAP, SEAT_TOP, seat_width, SEAT_HEIGHT)}
        self.seat_mode_buttons: Dict[int, Dict[str, pygame.Rect]] = {}
        self.seat_depth_buttons: Dict[int, Dict[str, pygame.Rect]] = {}
        self.seat_depth_value_boxes: Dict[int, pygame.Rect] = {}
        self.seat_thread_buttons: Dict[int, Dict[str, pygame.Rect]] = {}
        self.seat_thread_value_boxes: Dict[int, pygame.Rect] = {}
        for side, card in self.seat_cards.items():
            control_left = card.left + SEAT_CONTROL_LEFT
            control_width = 48
            self.seat_mode_buttons[side] = {
                'human': pygame.Rect(
                    control_left,
                    card.top + SEAT_ROW_TOP,
                    control_width,
                    SEAT_CONTROL_HEIGHT,
                ),
                'baseline': pygame.Rect(
                    control_left + control_width + SEAT_CONTROL_GAP,
                    card.top + SEAT_ROW_TOP,
                    control_width,
                    SEAT_CONTROL_HEIGHT,
                ),
                'nnue': pygame.Rect(
                    control_left + 2 * (control_width + SEAT_CONTROL_GAP),
                    card.top + SEAT_ROW_TOP,
                    control_width,
                    SEAT_CONTROL_HEIGHT,
                ),
            }
            minus = pygame.Rect(
                control_left,
                card.top + SEAT_ROW_TOP + SEAT_ROW_STEP,
                control_width,
                SEAT_CONTROL_HEIGHT,
            )
            value = pygame.Rect(
                minus.right + SEAT_CONTROL_GAP,
                minus.top,
                control_width,
                SEAT_CONTROL_HEIGHT,
            )
            plus = pygame.Rect(
                value.right + SEAT_CONTROL_GAP,
                minus.top,
                control_width,
                SEAT_CONTROL_HEIGHT,
            )
            self.seat_depth_buttons[side] = {'minus': minus, 'plus': plus}
            self.seat_depth_value_boxes[side] = value
            thread_minus = minus.move(0, SEAT_ROW_STEP)
            thread_value = value.move(0, SEAT_ROW_STEP)
            thread_plus = plus.move(0, SEAT_ROW_STEP)
            self.seat_thread_buttons[side] = {
                'minus': thread_minus,
                'plus': thread_plus,
            }
            self.seat_thread_value_boxes[side] = thread_value
        self.update_drawing(drawing)

    def update_drawing(self, drawing: Drawing) -> None:
        self.drawing = drawing
        self.surface = drawing.new_surface((PANEL_RIGHT, PANEL_BOTTOM - PANEL_TOP))
        self.title_font = drawing.font(26, bold=True)
        self.body_font = drawing.font(20)
        self.small_font = drawing.font(16)
        self.score_display = ScoreDisplay.from_drawing(drawing)
        self.evaluation_text_font = self.score_display.mate_font
        self.depth_number_font = self.score_display.number_font
        self.control_number_font = drawing.tabular_font(24)

    def __getattr__(self, name: str) -> object:
        state = self.__dict__.get('state')
        if state is not None and hasattr(state, name):
            return getattr(state, name)
        raise AttributeError(name)

    @property
    def screen(self) -> pygame.Surface:
        return self.surface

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

    def present(self, state: InfoPanelState) -> None:
        self.state = state

    def draw(self, state: InfoPanelState) -> None:
        self.present(state)
        self.surface.fill(PANEL)
        self._draw_panel()

    @staticmethod
    def _side_name(side: int) -> str:
        return '红方' if side == RED else '黑方'

    def _history_row_count(self) -> int:
        rounds = (len(self.history_notation) + 1) // 2
        return (rounds + 1) // 2

    def reset_history_view(self) -> None:
        self.history_follow_latest = True
        self.history_first_row = 0

    def scroll_history(self, pages: int) -> None:
        total_rows = self._history_row_count()
        visible_rows = max(1, self.history_visible_rows)
        max_first = max(0, total_rows - visible_rows)
        first = max_first if self.history_follow_latest else self.history_first_row
        first = max(0, min(max_first, first + pages * visible_rows))
        self.history_first_row = first
        self.history_follow_latest = first == max_first

    def scroll_to_start(self) -> None:
        self.history_follow_latest = False
        self.history_first_row = 0

    def show_latest(self) -> None:
        self.history_follow_latest = True
        self.history_first_row = 0

    def history_can_scroll(self) -> bool:
        return self._history_row_count() > self.history_visible_rows

    def command_at(self, point: Tuple[int, int]) -> Optional[Tuple[str, ...]]:
        if self.undo_button.collidepoint(point): return ('undo',)
        if self.redo_button.collidepoint(point): return ('redo',)
        if self.reset_button.collidepoint(point): return ('reset',)
        if self.load_button.collidepoint(point): return ('load',)
        if self.stop_button.collidepoint(point): return ('pause',)
        if self.flip_button.collidepoint(point): return ('flip',)
        if self.opening_book_button.collidepoint(point): return ('opening_book',)
        if self.variation_button.collidepoint(point): return ('variation',)
        if not self.history_follow_latest and self.history_latest_button.collidepoint(point):
            return ('latest',)
        for side in (RED, BLACK):
            for mode in ('human', 'baseline', 'nnue'):
                if self.seat_mode_buttons[side][mode].collidepoint(point):
                    return ('seat_mode', str(side), mode)
            if self.side_is_computer[side]:
                for action, delta in (('minus', -1), ('plus', 1)):
                    if self.seat_depth_buttons[side][action].collidepoint(point):
                        return ('depth', str(side), str(delta))
                    if self.seat_thread_buttons[side][action].collidepoint(point):
                        return ('threads', str(side), str(delta))
        if self.sound_classic_button.collidepoint(point): return ('sound', 'classic')
        if self.sound_wood_button.collidepoint(point): return ('sound', 'wood')
        return None

    def _draw_panel(self) -> None:
        panel_rect = pygame.Rect(
            PANEL_LEFT - PANEL_MARGIN,
            PANEL_TOP,
            PANEL_RIGHT - PANEL_LEFT + PANEL_MARGIN,
            PANEL_BOTTOM - PANEL_TOP,
        )
        self._draw_rect(self.screen, PANEL, panel_rect)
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
                card.top + SEAT_ROW_TOP + SEAT_CONTROL_HEIGHT / 2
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
            for row_index, (
                label_text,
                buttons,
                value_box,
                value,
            ) in enumerate(
                (
                    (
                        "深度",
                        self.seat_depth_buttons[side],
                        self.seat_depth_value_boxes[side],
                        self.search_depths[side],
                    ),
                    (
                        "线程",
                        self.seat_thread_buttons[side],
                        self.seat_thread_value_boxes[side],
                        self.search_threads[side],
                    ),
                ),
                start=1,
            ):
                row_center_y = (
                    card.top
                    + SEAT_ROW_TOP
                    + row_index * SEAT_ROW_STEP
                    + SEAT_CONTROL_HEIGHT / 2
                )
                for action, text in (("minus", "−"), ("plus", "+")):
                    self._draw_button(
                        buttons[action],
                        text,
                        enabled=computer,
                    )
                row_label = self.small_font.render(
                    label_text,
                    True,
                    MUTED if computer else (139, 135, 128),
                )
                row_ink = row_label.get_bounding_rect()
                self._blit(
                    self.screen,
                    row_label,
                    (
                        card.left + 16,
                        round(row_center_y - row_ink.centery),
                    ),
                )
                self._draw_value_box(
                    value_box,
                    str(value),
                    enabled=computer,
                    font=self.depth_number_font,
                )
            if computer:
                evaluation_center_y = (
                    card.top
                    + SEAT_EVALUATION_TOP
                    + SEAT_CONTROL_HEIGHT / 2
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
                        card.left + 16,
                        round(evaluation_center_y - evaluation_ink.centery),
                    ),
                )
                presentation = self.score_display.presentation(
                    self.side_scores[side],
                    terminal=self.side_terminals[side],
                    resolution=self.side_resolutions[side],
                )
                if presentation is not None:
                    text, color, font = presentation
                    evaluation = font.render(text, True, color)
                    evaluation_ink = evaluation.get_bounding_rect()
                    self._blit(
                        self.screen,
                        evaluation,
                        (
                            card.left + SEAT_CONTROL_LEFT,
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
        draw_button(
            self.drawing,
            self.screen,
            rect,
            text,
            self.small_font,
            enabled=enabled,
            selected=selected,
        )

    def _draw_value_box(
        self,
        rect: pygame.Rect,
        value: str,
        enabled: bool = True,
        font: Optional[_ScaledFont] = None,
    ) -> int:
        return draw_value_box(
            self.drawing,
            self.screen,
            rect,
            value,
            self.control_number_font if font is None else font,
            enabled=enabled,
        )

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

