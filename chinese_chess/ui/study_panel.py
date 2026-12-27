from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pygame

from chinese_chess.core.layout import BLACK, RED
from chinese_chess.study import StudyEntry, StudyGame, StudyNode, StudyState
from chinese_chess.study.engine import StudyEngineStatus

from .controls import draw_button, draw_value_box
from .drawing import Drawing, ScaledFont
from .score_display import ScoreDisplay
from .workspace import PANEL_HEIGHT


PANEL_WIDTH = 656

BACKGROUND = (232, 225, 211)
CARD = (244, 239, 227)
CARD_BORDER = (190, 181, 164)
TEXT = (38, 36, 34)
MUTED = (101, 94, 84)
ACCENT = (139, 54, 43)
CURRENT_TOKEN = (218, 191, 157)
VARIATION_BAND = (237, 228, 212)

TITLE_POS = (24, 24)
META_POS = (24, 56)
META_WIDTH = 440
META_LINE_HEIGHT = 24
META_MAX_LINES = 3
CATALOG_BUTTON = pygame.Rect(408, 24, 56, 32)
CATALOG_OVERLAY = pygame.Rect(24, 56, PANEL_WIDTH - 48, 0)
CATALOG_HEADER_HEIGHT = 48
CATALOG_GROUP_HEIGHT = 40
CATALOG_GROUP_GAP = 8
CATALOG_ROW_HEIGHT = 32
CATALOG_COLUMNS = 3
CATALOG_COLUMN_GAP = 8
CATALOG_PADDING = 16
CATALOG_MAX_HEIGHT = PANEL_HEIGHT - 80
CATALOG_SCRIM_ALPHA = 70
CATALOG_GROUP_BUTTON_COLUMNS = 2
CATALOG_GROUP_BUTTON_HEIGHT = 48
CATALOG_GROUP_BUTTON_GAP = 8
CATALOG_BACK_WIDTH = 80

TREE_CARD = pygame.Rect(16, 144, PANEL_WIDTH - 32, 544)
TREE_VIEW = pygame.Rect(32, 176, PANEL_WIDTH - 64, 496)
SECTION_HEADER_HEIGHT = 28
ROW_HEIGHT = 28
SECTION_GAP = 8

NOTE_LINE = pygame.Rect(20, 104, PANEL_WIDTH - 40, 24)
NOTE_TEXT_WIDTH = NOTE_LINE.width
NOTE_OVERLAY = pygame.Rect(34, 360, PANEL_WIDTH - 68, 194)
NOTE_OVERLAY_VIEW = pygame.Rect(48, 402, PANEL_WIDTH - 96, 138)
NOTE_LINE_HEIGHT = 24

BUTTON_Y = 704
BUTTON_HEIGHT = 40

ENGINE_CARD = pygame.Rect(PANEL_WIDTH - 176, 24, 160, 96)
ENGINE_TOGGLE = pygame.Rect(ENGINE_CARD.right - 62, 31, 50, 26)
DEPTH_MINUS = pygame.Rect(ENGINE_CARD.right - 110, 60, 28, 26)
DEPTH_VALUE = pygame.Rect(DEPTH_MINUS.right + 2, 60, 38, 26)
DEPTH_PLUS = pygame.Rect(DEPTH_VALUE.right + 2, 60, 28, 26)

RETURN_BUTTON = pygame.Rect(
    TREE_CARD.right - 102,
    TREE_CARD.top + 7,
    88,
    26,
)


def _fit_text(text: str, font: ScaledFont, width: int) -> str:
    if font.size(text)[0] <= width:
        return text
    suffix = "…"
    while text and font.size(text + suffix)[0] > width:
        text = text[:-1]
    return text + suffix


def _wrapped_lines(text: str, font: ScaledFont, width: int) -> List[str]:
    lines: List[str] = []
    for paragraph in text.splitlines() or [""]:
        if not paragraph:
            lines.append("")
            continue
        line = ""
        for character in paragraph:
            trial = line + character
            if line and font.size(trial)[0] > width:
                lines.append(line)
                line = character
            else:
                line = trial
        if line:
            lines.append(line)
    return lines


def _ink_bounds(font: ScaledFont, text: str) -> Tuple[float, float]:
    native = font.render(text, True, (0, 0, 0)).native
    bounds = native.get_bounding_rect(min_alpha=1)
    return bounds.top / font.scale, bounds.height / font.scale


@dataclass(frozen=True)
class _Section:
    title: str
    node_ids: Tuple[str, ...]
    is_variation: bool
    is_red: Optional[bool]


@dataclass(frozen=True)
class _LabelLayout:
    text: str
    x: int
    y: int


@dataclass(frozen=True)
class _TokenLayout:
    node_id: str
    text: str
    x: int
    y: int
    width: int
    is_red: bool
    variation_count: int
    variation_target: Optional[str]


@dataclass(frozen=True)
class _SectionLayout:
    title: str
    top: int
    bottom: int
    is_variation: bool
    is_red: Optional[bool]
    labels: Tuple[_LabelLayout, ...]
    tokens: Tuple[_TokenLayout, ...]


class StudyPanel:
    """Compact study scoresheet with clickable moves and clearly grouped lines."""

    def __init__(
        self,
        drawing: Drawing,
        studies: Sequence[StudyEntry],
        catalog_provider: Optional[Callable[[], Sequence[StudyEntry]]] = None,
    ) -> None:
        self._catalog_provider = catalog_provider
        self._studies = tuple(studies)
        self._entry_by_id = {entry.id: entry for entry in self._studies}
        self.tree_scroll = 0
        self.note_scroll = 0
        self._row_rects: Dict[str, pygame.Rect] = {}
        self._variation_rects: List[Tuple[pygame.Rect, str]] = []
        self._note_lines: List[str] = []
        self._note_text = ""
        self._note_attribution = ""
        self._note_overflow = False
        self._note_open = False
        self._last_current: Optional[str] = None
        self._last_comment: Optional[Tuple[str, str]] = None
        self._follow_requested = True
        self._return_button_visible = False
        self._catalog_open = False
        self._catalog_group: Optional[str] = None
        self._catalog_group_index = 0
        self._catalog_current_id = ""
        self._catalog_index = 0
        self._catalog_scroll = 0
        self._catalog_groups = self._build_catalog_groups(studies)
        self._notice = ""
        self._buttons: Dict[str, pygame.Rect] = {
            "previous": pygame.Rect(16, BUTTON_Y, 72, BUTTON_HEIGHT),
            "next": pygame.Rect(104, BUTTON_Y, 72, BUTTON_HEIGHT),
            "undo": pygame.Rect(200, BUTTON_Y, 56, BUTTON_HEIGHT),
            "redo": pygame.Rect(272, BUTTON_Y, 56, BUTTON_HEIGHT),
            "return": pygame.Rect(352, BUTTON_Y, 88, BUTTON_HEIGHT),
            "reset": pygame.Rect(456, BUTTON_Y, 56, BUTTON_HEIGHT),
            "engine": pygame.Rect(536, BUTTON_Y, 104, BUTTON_HEIGHT),
        }
        self.update_drawing(drawing)

    def update_drawing(self, drawing: Drawing) -> None:
        self.drawing = drawing
        self.ui_scale = drawing.scale
        self.title_font = drawing.font(28, bold=True)
        self.heading_font = drawing.font(15, bold=True)
        self.catalog_title_font = drawing.font(24, bold=True)
        self.group_title_font = drawing.font(16, bold=True)
        self.body_font = drawing.font(16)
        self.label_font = drawing.font(14)
        self.marker_font = drawing.font(14, bold=True)
        self.small_font = drawing.font(15)
        self.key_label_font = drawing.font(14)
        self.meta_font = drawing.font(15)
        self.result_font = drawing.font(24, bold=True)
        self.button_font = drawing.font(15, bold=True)
        self.score_display = ScoreDisplay.from_drawing(drawing)
        self.depth_number_font = self.score_display.number_font
        self.evaluation_text_font = self.score_display.mate_font
        self.surface = drawing.new_surface((PANEL_WIDTH, PANEL_HEIGHT))
        self._catalog_scrim = drawing.new_surface(
            (PANEL_WIDTH, PANEL_HEIGHT),
            pygame.SRCALPHA,
        )
        self._catalog_scrim.fill((0, 0, 0, CATALOG_SCRIM_ALPHA))

    def _text(
        self,
        surface: pygame.Surface,
        text: str,
        font: ScaledFont,
        color: Tuple[int, int, int],
        position: Tuple[int, int],
    ) -> None:
        self.drawing.blit(surface, font.render(text, True, color), position)

    def _trace_line(
        self,
        game: StudyGame,
        start_id: str,
    ) -> Tuple[List[str], Tuple[str, ...]]:
        node_ids: List[str] = []
        current_id = start_id
        while True:
            node_ids.append(current_id)
            children = game.nodes[current_id].child_ids
            if len(children) != 1:
                return node_ids, children
            current_id = children[0]

    def _sections(self, game: StudyGame) -> List[_Section]:
        mainline: List[str] = []
        current_id = game.root_id
        while True:
            mainline.append(current_id)
            children = game.nodes[current_id].child_ids
            if not children:
                break
            current_id = children[0]
        sections = [
            _Section(
                title="主变",
                node_ids=tuple(mainline),
                is_variation=False,
                is_red=None,
            )
        ]

        def add_branches(node_ids: Sequence[str], prefix: str = "") -> None:
            for node_id in node_ids:
                children = game.nodes[node_id].child_ids
                if len(children) < 2:
                    continue
                main_child = game.nodes[children[0]]
                anchor = (main_child.depth + 1) // 2
                side = "红" if main_child.depth % 2 else "黑"
                for index, child_id in enumerate(children[1:], start=1):
                    local = "{}{}变{}".format(side, anchor, index)
                    title = "{}·{}".format(prefix, local) if prefix else local
                    line, _ = self._trace_line(game, child_id)
                    sections.append(
                        _Section(
                            title=title,
                            node_ids=tuple(line),
                            is_variation=True,
                            is_red=side == "红",
                        )
                    )
                    add_branches(line, title)

        add_branches(mainline)
        return sections

    def _layout(
        self,
        game: StudyGame,
    ) -> Tuple[List[_SectionLayout], Dict[str, pygame.Rect]]:
        def branch_info(node: StudyNode) -> Tuple[int, Optional[str]]:
            if node.parent_id is None:
                return 0, None
            children = game.nodes[node.parent_id].child_ids
            if len(children) < 2 or children[0] != node.id:
                return 0, None
            return len(children) - 1, children[1]

        sections: List[_SectionLayout] = []
        offsets: Dict[str, pygame.Rect] = {}
        cursor = 0
        column_width = (TREE_VIEW.width - 8) // 2
        for section in self._sections(game):
            top = cursor
            if game.root_id in section.node_ids:
                offsets[game.root_id] = pygame.Rect(
                    0,
                    top,
                    TREE_VIEW.width - 14,
                    SECTION_HEADER_HEIGHT,
                )
            cursor += SECTION_HEADER_HEIGHT + 2
            labels: List[_LabelLayout] = []
            tokens: List[_TokenLayout] = []
            rounds: List[int] = []
            by_round: Dict[int, Dict[int, StudyNode]] = {}
            for node_id in section.node_ids:
                node = game.nodes[node_id]
                if node.move is None or node.notation is None:
                    continue
                round_number = (node.depth + 1) // 2
                if round_number not in by_round:
                    by_round[round_number] = {}
                    rounds.append(round_number)
                color = node.move.piece // 7
                by_round[round_number][color] = node
            for index in range(0, len(rounds), 2):
                row_rounds = rounds[index:index + 2]
                for column, round_number in enumerate(row_rounds):
                    x = column * (column_width + 8)
                    y = cursor
                    labels.append(_LabelLayout("{}.".format(round_number), x, y))
                    round_nodes = by_round[round_number]
                    red = round_nodes.get(RED)
                    black = round_nodes.get(BLACK)
                    red_x = x + 24
                    if red is None:
                        labels.append(_LabelLayout("…", red_x, y))
                    else:
                        variation_count, variation_target = branch_info(red)
                        token_width = self.body_font.size(red.notation or "")[0] + 6
                        tokens.append(
                            _TokenLayout(
                                node_id=red.id,
                                text=red.notation or "",
                                x=red_x,
                                y=y,
                                width=token_width,
                                is_red=True,
                                variation_count=variation_count,
                                variation_target=variation_target,
                            )
                        )
                        offsets[red.id] = pygame.Rect(
                            red_x,
                            y,
                            token_width,
                            ROW_HEIGHT,
                        )
                    if black is not None:
                        variation_count, variation_target = branch_info(black)
                        token_width = self.body_font.size(black.notation or "")[0] + 6
                        black_x = x + 155
                        tokens.append(
                            _TokenLayout(
                                node_id=black.id,
                                text=black.notation or "",
                                x=black_x,
                                y=y,
                                width=token_width,
                                is_red=False,
                                variation_count=variation_count,
                                variation_target=variation_target,
                            )
                        )
                        offsets[black.id] = pygame.Rect(
                            black_x,
                            y,
                            token_width,
                            ROW_HEIGHT,
                        )
                cursor += ROW_HEIGHT
            bottom = cursor
            cursor += SECTION_GAP
            sections.append(
                _SectionLayout(
                    title=section.title,
                    top=top,
                    bottom=bottom,
                    is_variation=section.is_variation,
                    is_red=section.is_red,
                    labels=tuple(labels),
                    tokens=tuple(tokens),
                )
            )
        return sections, offsets

    def _draw_header(
        self,
        surface: pygame.Surface,
        state: StudyState,
        engine: StudyEngineStatus,
    ) -> None:
        game = state.game
        conclusions = [("谱载", game.claimed_result)]
        if game.revised_result:
            conclusions.append(("校订", game.revised_result))
        block_widths = [
            (self.key_label_font.size(label)[0] + 4 if label else 0)
            + self.result_font.size(value)[0]
            for label, value in conclusions
        ]
        conclusion_width = sum(block_widths) + 10 * (len(block_widths) - 1)
        available_width = CATALOG_BUTTON.left - TITLE_POS[0] - 8
        title_width = (
            available_width
            - conclusion_width
            - 8
        )
        title = _fit_text(game.title, self.title_font, title_width)
        self._text(
            surface,
            title,
            self.title_font,
            TEXT,
            TITLE_POS,
        )
        title_ink_top, title_ink_height = _ink_bounds(self.title_font, title)
        title_bottom = TITLE_POS[1] + title_ink_top + title_ink_height
        cursor_x = TITLE_POS[0] + self.title_font.size(title)[0] + 10
        for index, (label, value) in enumerate(conclusions):
            label_width = 0
            if label:
                label_width, _ = self.key_label_font.size(label)
                label_ink_top, label_ink_height = _ink_bounds(
                    self.key_label_font,
                    label,
                )
                self._text(
                    surface,
                    label,
                    self.key_label_font,
                    MUTED,
                    (
                        cursor_x,
                        round(title_bottom - label_ink_top - label_ink_height),
                    ),
                )
            value_ink_top, value_ink_height = _ink_bounds(
                self.result_font,
                value,
            )
            self._text(
                surface,
                value,
                self.result_font,
                ACCENT,
                (
                    cursor_x + label_width + (4 if label else 0),
                    round(title_bottom - value_ink_top - value_ink_height),
                ),
            )
            if index + 1 < len(conclusions):
                cursor_x += block_widths[index] + 10
        draw_button(
            self.drawing,
            surface,
            CATALOG_BUTTON,
            "选局",
            self.small_font,
            selected=self._catalog_open,
        )
        entry = self._entry_by_id.get(game.id)
        primary_parts = []
        if not (entry and entry.group_note):
            if game.original_author:
                primary_parts.append(game.original_author)
            work = game.original_work
            if work and not (work.startswith("《") and work.endswith("》")):
                work = "《{}》".format(work)
            if work:
                primary_parts.append(work)
            date = game.publication_era
            if game.publication_year is not None:
                date = "{}（{}）".format(date or "", game.publication_year).strip()
            if date:
                primary_parts.append(date)
        comment = (
            None
            if state.is_deviated
            else state.game.nodes[state.current.id].comment
        )
        meta_lines: List[str] = []
        if primary_parts:
            meta_lines.append(
                _fit_text(
                    "·".join(primary_parts),
                    self.meta_font,
                    META_WIDTH,
                )
            )
        if game.alias:
            meta_lines.append(
                _fit_text(
                    "别名：" + game.alias,
                    self.meta_font,
                    META_WIDTH,
                )
            )
        if game.move_source:
            source_lines = _wrapped_lines(
                "着法来源：" + game.move_source,
                self.meta_font,
                META_WIDTH,
            )
            if len(source_lines) > 2:
                source_lines = source_lines[:1] + [
                    _fit_text(
                        "".join(source_lines[1:]),
                        self.meta_font,
                        META_WIDTH,
                    )
                ]
            meta_lines.extend(source_lines[:2])
        if comment is not None:
            note_text = comment.text.replace("\n", " ")
            display = (
                "{}：{}".format(comment.attribution, note_text)
                if comment.attribution
                else note_text
            )
            if display:
                line = _fit_text(display, self.meta_font, META_WIDTH)
                if len(meta_lines) >= META_MAX_LINES:
                    meta_lines[-1] = line
                else:
                    meta_lines.append(line)
        for index, line in enumerate(meta_lines[:META_MAX_LINES]):
            self._text(
                surface,
                line,
                self.meta_font,
                MUTED,
                (META_POS[0], META_POS[1] + index * META_LINE_HEIGHT),
            )
        self._draw_engine_controls(surface, engine)

    def _draw_engine_controls(
        self,
        surface: pygame.Surface,
        engine: StudyEngineStatus,
    ) -> None:
        self.drawing.rect(
            surface,
            CARD,
            ENGINE_CARD,
            border_radius=10,
        )
        self.drawing.rect(
            surface,
            CARD_BORDER,
            ENGINE_CARD,
            1,
            border_radius=10,
        )
        label_x = ENGINE_CARD.left + 12
        continuous_label = "连续推演"
        _, label_height = self.small_font.size(continuous_label)
        self._text(
            surface,
            continuous_label,
            self.small_font,
            MUTED,
            (
                label_x,
                ENGINE_TOGGLE.centery - label_height // 2,
            ),
        )
        draw_button(
            self.drawing,
            surface,
            ENGINE_TOGGLE,
            "开启" if engine.continuous else "关闭",
            self.small_font,
            selected=engine.continuous,
        )
        depth_label = "深度"
        depth_width, depth_height = self.small_font.size(depth_label)
        self._text(
            surface,
            depth_label,
            self.small_font,
            MUTED,
            (
                label_x,
                DEPTH_MINUS.centery - depth_height // 2,
            ),
        )
        draw_button(
            self.drawing,
            surface,
            DEPTH_MINUS,
            "−",
            self.small_font,
        )
        draw_value_box(
            self.drawing,
            surface,
            DEPTH_VALUE,
            str(engine.depth),
            self.depth_number_font,
        )
        draw_button(
            self.drawing,
            surface,
            DEPTH_PLUS,
            "+",
            self.small_font,
        )

        score_font = self.depth_number_font
        if engine.error:
            score_text = _fit_text(engine.error, self.small_font, 92)
            score_color = ACCENT
            score_font = self.small_font
        elif engine.searching and engine.score is None:
            score_text = "计算中"
            score_color = MUTED
            score_font = self.small_font
        elif engine.score is None:
            score_text = "—"
            score_color = MUTED
        else:
            presentation = self.score_display.presentation(
                engine.score,
                mate_labels=("红胜", "黑胜"),
                mate_join="",
            )
            if presentation is None:
                score_text, score_color = "—", MUTED
            else:
                score_text, score_color, score_font = presentation
        score_width, _ = score_font.size(score_text)
        score_y = ENGINE_CARD.bottom - 28
        self._text(
            surface,
            "红方分",
            self.small_font,
            MUTED,
            (label_x, score_y),
        )
        self._text(
            surface,
            score_text,
            score_font,
            score_color,
            (ENGINE_CARD.right - 12 - score_width, score_y),
        )

    def _current_is_visible(
        self,
        current_id: Optional[str],
        offsets: Dict[str, pygame.Rect],
    ) -> bool:
        if current_id is None:
            return True
        relative = offsets.get(current_id)
        if relative is None:
            return True
        return (
            relative.top - self.tree_scroll >= 0
            and relative.bottom - self.tree_scroll <= TREE_VIEW.height
        )

    def _follow_current(
        self,
        current_id: str,
        offsets: Dict[str, pygame.Rect],
        max_scroll: int,
    ) -> None:
        relative = offsets.get(current_id)
        if relative is None:
            return
        top = relative.top - self.tree_scroll
        bottom = relative.bottom - self.tree_scroll
        if top < 0:
            self.tree_scroll = max(0, relative.top - 4)
        elif bottom > TREE_VIEW.height:
            self.tree_scroll = min(
                max_scroll,
                relative.bottom - TREE_VIEW.height + 4,
            )
        self.tree_scroll = max(0, min(max_scroll, self.tree_scroll))

    def _draw_tree(
        self,
        surface: pygame.Surface,
        state: StudyState,
    ) -> None:
        game = state.game
        current_id = None if state.is_deviated else state.current.id
        origin_id = state.current.id if state.is_deviated else None
        self.drawing.rect(surface, CARD, TREE_CARD, 1, border_radius=10)
        self.drawing.rect(surface, CARD_BORDER, TREE_CARD, 1, border_radius=10)
        self._text(
            surface,
            "棋谱",
            self.heading_font,
            TEXT,
            (TREE_CARD.left + 14, TREE_CARD.top + 11),
        )
        if self._notice:
            self._text(
                surface,
                _fit_text(self._notice, self.small_font, 380),
                self.small_font,
                ACCENT,
                (TREE_CARD.left + 60, TREE_CARD.top + 12),
            )
        elif state.is_deviated:
            status = "偏离谱着 · 自由着法 {} 步".format(
                state.free_move_count
            )
            if state.free_last_by_engine:
                status += " · 引擎"
            self._text(
                surface,
                status,
                self.small_font,
                ACCENT,
                (TREE_CARD.left + 60, TREE_CARD.top + 12),
            )

        sections, offsets = self._layout(game)
        content_height = max(
            (section.bottom for section in sections),
            default=0,
        )
        max_scroll = max(0, content_height - TREE_VIEW.height)
        if current_id != self._last_current:
            self._last_current = current_id
            if current_id is not None:
                self._follow_requested = True
            self._note_open = False
            self.note_scroll = 0
        if self._follow_requested and current_id is not None:
            self._follow_current(current_id, offsets, max_scroll)
            self._follow_requested = False
        else:
            self.tree_scroll = max(0, min(max_scroll, self.tree_scroll))
        self._return_button_visible = (
            current_id is not None
            and not self._current_is_visible(current_id, offsets)
        )

        self._row_rects.clear()
        self._variation_rects.clear()
        previous_clip = surface.get_clip()
        surface.set_clip(self.drawing.rect_px(TREE_VIEW))
        for section in sections:
            section_top = TREE_VIEW.top + section.top - self.tree_scroll
            section_bottom = TREE_VIEW.top + section.bottom - self.tree_scroll
            if section_bottom <= TREE_VIEW.top or section_top >= TREE_VIEW.bottom:
                continue
            if section.is_variation:
                self.drawing.rect(
                    surface,
                    VARIATION_BAND,
                    pygame.Rect(
                        TREE_VIEW.left - 2,
                        section_top,
                        TREE_VIEW.width - 12,
                        section_bottom - section_top,
                    ),
                    border_radius=4,
                )
            self.drawing.rect(
                surface,
                (
                    ACCENT
                    if section.is_red
                    else TEXT
                    if section.is_variation
                    else (157, 132, 102)
                ),
                pygame.Rect(TREE_VIEW.left, section_top + 2, 3, 20),
                border_radius=1,
            )
            self._text(
                surface,
                section.title,
                self.heading_font,
                (
                    ACCENT
                    if section.is_red
                    else TEXT
                    if section.is_variation
                    else MUTED
                ),
                (TREE_VIEW.left + 10, section_top + 1),
            )
            for label in section.labels:
                self._text(
                    surface,
                    label.text,
                    self.label_font,
                    MUTED,
                    (
                        TREE_VIEW.left + label.x,
                        TREE_VIEW.top + label.y - self.tree_scroll + 2,
                    ),
                )
            for token in section.tokens:
                top = TREE_VIEW.top + token.y - self.tree_scroll
                rect = pygame.Rect(
                    TREE_VIEW.left + token.x,
                    top,
                    token.width,
                    ROW_HEIGHT,
                )
                self._row_rects[token.node_id] = rect
                if token.node_id == current_id:
                    self.drawing.rect(
                        surface,
                        CURRENT_TOKEN,
                        rect,
                        border_radius=4,
                    )
                    color = ACCENT
                elif token.node_id == origin_id:
                    self.drawing.rect(
                        surface,
                        ACCENT,
                        rect,
                        1,
                        border_radius=4,
                    )
                    color = ACCENT if token.is_red else TEXT
                else:
                    color = ACCENT if token.is_red else TEXT
                self._text(
                    surface,
                    token.text,
                    self.body_font,
                    color,
                    (rect.left + 3, top + 1),
                )
                if token.variation_count and token.variation_target:
                    marker = "共{}变".format(token.variation_count)
                    marker_width = self.marker_font.size(marker)[0]
                    marker_rect = pygame.Rect(
                        rect.right + 1,
                        top,
                        marker_width,
                        ROW_HEIGHT,
                    )
                    visible_rect = marker_rect.clip(TREE_VIEW)
                    if visible_rect.width and visible_rect.height:
                        self._variation_rects.append(
                            (visible_rect, token.variation_target)
                        )
                    self._text(
                        surface,
                        marker,
                        self.marker_font,
                        ACCENT if token.is_red else TEXT,
                        (marker_rect.left, top + 3),
                    )

        root_rect = offsets.get(game.root_id)
        if root_rect is not None:
            root_screen_rect = pygame.Rect(
                TREE_VIEW.left,
                TREE_VIEW.top + root_rect.top - self.tree_scroll,
                root_rect.width,
                SECTION_HEADER_HEIGHT,
            )
            self._row_rects[game.root_id] = root_screen_rect
            if game.root_id == current_id:
                self.drawing.rect(
                    surface,
                    CURRENT_TOKEN,
                    root_screen_rect,
                    border_radius=4,
                )
                self._text(
                    surface,
                    sections[0].title,
                    self.heading_font,
                    ACCENT,
                    (TREE_VIEW.left + 10, root_screen_rect.top + 1),
                )
            elif game.root_id == origin_id:
                self.drawing.rect(
                    surface,
                    ACCENT,
                    root_screen_rect,
                    1,
                    border_radius=4,
                )
        surface.set_clip(previous_clip)

        if self._return_button_visible:
            draw_button(
                self.drawing,
                surface,
                RETURN_BUTTON,
                "回到当前",
                self.small_font,
            )

        if max_scroll:
            track = pygame.Rect(
                TREE_VIEW.right - 4,
                TREE_VIEW.top + 2,
                3,
                TREE_VIEW.height - 4,
            )
            self.drawing.rect(surface, (218, 209, 193), track, border_radius=2)
            thumb_height = max(
                30,
                round(track.height * TREE_VIEW.height / content_height),
            )
            thumb_top = track.top + round(
                (track.height - thumb_height) * self.tree_scroll / max_scroll
            )
            self.drawing.rect(
                surface,
                (146, 133, 112),
                pygame.Rect(track.left, thumb_top, track.width, thumb_height),
                border_radius=2,
            )

    def _draw_note_line(
        self,
        surface: pygame.Surface,
        state: StudyState,
    ) -> None:
        comment = (
            None
            if state.is_deviated
            else state.game.nodes[state.current.id].comment
        )
        text = comment.text if comment is not None else ""
        attribution = comment.attribution if comment is not None else ""
        key = (attribution, text)
        if key != self._last_comment:
            self._last_comment = key
            self._note_text = text
            self._note_attribution = attribution
            self._note_lines = _wrapped_lines(
                text,
                self.body_font,
                NOTE_OVERLAY_VIEW.width,
            )
            display_text = (
                "{}：{}".format(attribution, text)
                if attribution and text
                else text
            )
            self._note_overflow = (
                self.small_font.size(display_text)[0] > NOTE_TEXT_WIDTH
                or "\n" in text
            )
            self._note_open = False
            self.note_scroll = 0

    def _draw_note_overlay(self, surface: pygame.Surface) -> None:
        if not self._note_open or not self._note_text:
            return
        self.drawing.rect(surface, (247, 243, 234), NOTE_OVERLAY, border_radius=10)
        self.drawing.rect(surface, ACCENT, NOTE_OVERLAY, 1, border_radius=10)
        heading = self._note_attribution or "说明"
        self._text(
            surface,
            heading,
            self.heading_font,
            ACCENT,
            (NOTE_OVERLAY.left + 14, NOTE_OVERLAY.top + 11),
        )
        max_scroll = max(
            0,
            len(self._note_lines) * NOTE_LINE_HEIGHT
            - NOTE_OVERLAY_VIEW.height,
        )
        self.note_scroll = max(0, min(max_scroll, self.note_scroll))
        previous_clip = surface.get_clip()
        surface.set_clip(self.drawing.rect_px(NOTE_OVERLAY_VIEW))
        for index, line in enumerate(self._note_lines):
            top = (
                NOTE_OVERLAY_VIEW.top
                + index * NOTE_LINE_HEIGHT
                - self.note_scroll
            )
            if NOTE_OVERLAY_VIEW.top <= top < NOTE_OVERLAY_VIEW.bottom:
                self._text(
                    surface,
                    line,
                    self.body_font,
                    TEXT,
                    (NOTE_OVERLAY_VIEW.left, top),
                )
        surface.set_clip(previous_clip)

    def _draw_buttons(
        self,
        surface: pygame.Surface,
        state: StudyState,
        engine: StudyEngineStatus,
    ) -> None:
        labels = (
            ("previous", "上一步", state.can_previous),
            ("next", "下一步", state.can_next),
            ("undo", "悔棋", state.can_undo),
            ("redo", "重走", state.can_redo),
            ("return", "回到谱线", state.can_return_to_line),
            ("reset", "复位", state.can_reset),
            (
                "engine",
                "停止" if engine.searching or engine.continuous else "引擎走一步",
                True,
            ),
        )
        for action, label, enabled in labels:
            rect = self._buttons[action]
            draw_button(
                self.drawing,
                surface,
                rect,
                label,
                self.button_font,
                enabled=enabled,
            )

    @staticmethod
    def _build_catalog_groups(
        studies: Sequence[StudyEntry],
    ) -> List[Tuple[str, List[Tuple[int, StudyEntry]]]]:
        groups: List[Tuple[str, List[Tuple[int, StudyEntry]]]] = []
        for index, entry in enumerate(studies):
            if not groups or groups[-1][0] != entry.category:
                groups.append((entry.category, []))
            groups[-1][1].append((index, entry))
        return groups

    def set_studies(self, studies: Sequence[StudyEntry]) -> None:
        self._studies = tuple(studies)
        self._entry_by_id = {entry.id: entry for entry in self._studies}
        self._catalog_groups = self._build_catalog_groups(self._studies)
        if not self._catalog_open:
            return
        if self._catalog_group is None:
            self._catalog_group_index = min(
                self._catalog_group_index,
                max(0, len(self._catalog_groups) - 1),
            )
            return
        groups = dict(self._catalog_groups)
        if self._catalog_group not in groups:
            self._catalog_group = None
            self._catalog_scroll = 0
            return
        self._catalog_group_index = next(
            (
                index
                for index, (name, _) in enumerate(self._catalog_groups)
                if name == self._catalog_group
            ),
            0,
        )
        items = groups[self._catalog_group]
        selected_id = (
            self._studies[self._catalog_index].id
            if 0 <= self._catalog_index < len(self._studies)
            else self._catalog_current_id
        )
        self._catalog_index = next(
            (index for index, entry in items if entry.id == selected_id),
            items[0][0] if items else 0,
        )
        self._catalog_scroll = 0
        self._ensure_catalog_visible()

    def _catalog_group_buttons(self) -> List[Tuple[str, pygame.Rect]]:
        left = CATALOG_PADDING
        usable = CATALOG_OVERLAY.width - CATALOG_PADDING * 2
        gap = 16
        column_width = (
            (usable - gap * (CATALOG_GROUP_BUTTON_COLUMNS - 1))
            // CATALOG_GROUP_BUTTON_COLUMNS
            // 8
            * 8
        )
        buttons = []
        for index, (category, _) in enumerate(self._catalog_groups):
            column = index % CATALOG_GROUP_BUTTON_COLUMNS
            line = index // CATALOG_GROUP_BUTTON_COLUMNS
            buttons.append(
                (
                    category,
                    pygame.Rect(
                        left + column * (column_width + gap),
                        CATALOG_HEADER_HEIGHT
                        + line
                        * (CATALOG_GROUP_BUTTON_HEIGHT + CATALOG_GROUP_BUTTON_GAP),
                        column_width,
                        CATALOG_GROUP_BUTTON_HEIGHT,
                    ),
                )
            )
        return buttons

    def _catalog_back_rect(self) -> pygame.Rect:
        return pygame.Rect(CATALOG_PADDING, 8, CATALOG_BACK_WIDTH, 32)

    def _catalog_content(
        self,
    ) -> Tuple[
        List[Tuple[int, pygame.Rect]],
        List[Tuple[str, str, pygame.Rect]],
        int,
    ]:
        if self._catalog_group is None:
            return [], [], 0
        left = CATALOG_PADDING
        usable = CATALOG_OVERLAY.width - CATALOG_PADDING * 2
        column_width = (
            (usable - CATALOG_COLUMN_GAP * (CATALOG_COLUMNS - 1))
            // CATALOG_COLUMNS
            // 8
            * 8
        )
        rows: List[Tuple[int, pygame.Rect]] = []
        titles: List[Tuple[str, str, pygame.Rect]] = []
        y = CATALOG_HEADER_HEIGHT
        items = dict(self._catalog_groups).get(self._catalog_group, [])
        sections: List[Tuple[Tuple[int, str], List[Tuple[int, StudyEntry]]]] = []
        for index, entry in items:
            key = (entry.work_order[0], entry.volume_label)
            if not sections or sections[-1][0] != key:
                sections.append((key, []))
            sections[-1][1].append((index, entry))
        for (_, volume_label), section_items in sections:
            if volume_label:
                titles.append(
                    (
                        volume_label,
                        "{} 局".format(len(section_items)),
                        pygame.Rect(left, y, usable, CATALOG_GROUP_HEIGHT),
                    )
                )
                y += CATALOG_GROUP_HEIGHT
            for offset, (index, _) in enumerate(section_items):
                column = offset % CATALOG_COLUMNS
                line = offset // CATALOG_COLUMNS
                rows.append(
                    (
                        index,
                        pygame.Rect(
                            left + column * (column_width + CATALOG_COLUMN_GAP),
                            y + line * CATALOG_ROW_HEIGHT,
                            column_width,
                            CATALOG_ROW_HEIGHT,
                        ),
                    )
                )
            lines = (len(section_items) + CATALOG_COLUMNS - 1) // CATALOG_COLUMNS
            y += lines * CATALOG_ROW_HEIGHT + CATALOG_GROUP_GAP
        return rows, titles, y + CATALOG_PADDING

    def _catalog_height(self) -> int:
        if self._catalog_group is None:
            lines = (
                len(self._catalog_groups) + CATALOG_GROUP_BUTTON_COLUMNS - 1
            ) // CATALOG_GROUP_BUTTON_COLUMNS
            return (
                CATALOG_HEADER_HEIGHT
                + lines * CATALOG_GROUP_BUTTON_HEIGHT
                + max(0, lines - 1) * CATALOG_GROUP_BUTTON_GAP
                + CATALOG_PADDING
            )
        return self._catalog_content()[2]

    def _catalog_rect(self) -> pygame.Rect:
        return pygame.Rect(
            CATALOG_OVERLAY.left,
            CATALOG_OVERLAY.top,
            CATALOG_OVERLAY.width,
            min(self._catalog_height(), CATALOG_MAX_HEIGHT),
        )

    def _catalog_viewport(self) -> pygame.Rect:
        overlay = self._catalog_rect()
        return pygame.Rect(
            overlay.left,
            overlay.top + CATALOG_HEADER_HEIGHT,
            overlay.width,
            overlay.height - CATALOG_HEADER_HEIGHT,
        )

    def _catalog_scroll_offset(self) -> int:
        if self._catalog_group is None:
            return 0
        return max(
            0,
            min(
                self._catalog_scroll,
                self._catalog_content()[2] - self._catalog_rect().height,
            ),
        )

    def _catalog_row(self, index: int) -> pygame.Rect:
        overlay = self._catalog_rect()
        scroll = self._catalog_scroll_offset()
        for row_index, rect in self._catalog_content()[0]:
            if row_index == index:
                return rect.move(overlay.left, overlay.top - scroll)
        return pygame.Rect(0, 0, 0, 0)

    def _ensure_catalog_visible(self) -> None:
        rows = self._catalog_content()[0]
        row = next(
            (rect for index, rect in rows if index == self._catalog_index),
            None,
        )
        if row is None:
            return
        viewport = self._catalog_viewport()
        scroll = self._catalog_scroll_offset()
        if row.top < scroll:
            self._catalog_scroll = row.top
        elif row.bottom > scroll + viewport.height:
            self._catalog_scroll = row.bottom - viewport.height

    def scroll_catalog(self, amount: int) -> None:
        if self._catalog_group is None:
            return
        self._catalog_scroll = max(
            0,
            self._catalog_scroll - amount * CATALOG_ROW_HEIGHT,
        )

    def _draw_catalog_groups(
        self,
        surface: pygame.Surface,
        overlay: pygame.Rect,
    ) -> None:
        self.drawing.rect(
            surface,
            (205, 197, 181),
            overlay.move(8, 8),
            border_radius=8,
        )
        self.drawing.rect(surface, CARD, overlay, border_radius=8)
        self.drawing.rect(surface, CARD_BORDER, overlay, 1, border_radius=8)
        self._text(
            surface,
            "选择棋局",
            self.catalog_title_font,
            TEXT,
            (overlay.left + 16, overlay.top + 8),
        )
        for index, (category, rect) in enumerate(self._catalog_group_buttons()):
            placed = rect.move(overlay.left, overlay.top)
            self.drawing.rect(
                surface,
                CURRENT_TOKEN
                if index == self._catalog_group_index
                else VARIATION_BAND,
                placed,
                border_radius=8,
            )
            self.drawing.rect(surface, CARD_BORDER, placed, 1, border_radius=8)
            self._text(
                surface,
                category,
                self.group_title_font,
                TEXT,
                (placed.left + 8, placed.top + 16),
            )
            count = "{} 局".format(len(self._catalog_groups[index][1]))
            main_top, main_height = _ink_bounds(self.group_title_font, category)
            count_top, count_height = _ink_bounds(self.label_font, count)
            count_y = placed.top + 16 + int(
                main_top + main_height - count_top - count_height
            )
            count_width = self.label_font.size(count)[0]
            self._text(
                surface,
                count,
                self.label_font,
                MUTED,
                (placed.right - 8 - count_width, count_y),
            )

    def _draw_catalog(
        self,
        surface: pygame.Surface,
        state: StudyState,
    ) -> None:
        if not self._catalog_open:
            return
        self.drawing.blit(surface, self._catalog_scrim, (0, 0))
        overlay = self._catalog_rect()
        if self._catalog_group is None:
            self._draw_catalog_groups(surface, overlay)
            return
        viewport = self._catalog_viewport()
        scroll = self._catalog_scroll_offset()
        rows, titles, _ = self._catalog_content()
        self.drawing.rect(
            surface,
            (205, 197, 181),
            overlay.move(8, 8),
            border_radius=8,
        )
        self.drawing.rect(surface, CARD, overlay, border_radius=8)
        self.drawing.rect(surface, CARD_BORDER, overlay, 1, border_radius=8)
        back = self._catalog_back_rect().move(overlay.left, overlay.top)
        draw_button(self.drawing, surface, back, "← 返回", self.label_font)
        category = self._catalog_group
        group_note = next(
            (
                items[0][1].group_note
                for name, items in self._catalog_groups
                if name == category
            ),
            "",
        )
        base_x = overlay.left + CATALOG_PADDING + CATALOG_BACK_WIDTH + 8
        self._text(
            surface,
            category,
            self.group_title_font,
            TEXT,
            (base_x, overlay.top + 16),
        )
        if group_note:
            label_width = self.group_title_font.size(category)[0]
            main_top, main_height = _ink_bounds(self.group_title_font, category)
            note_top, note_height = _ink_bounds(self.label_font, group_note)
            note_y = overlay.top + 16 + int(
                main_top + main_height - note_top - note_height
            )
            self._text(
                surface,
                group_note,
                self.label_font,
                MUTED,
                (base_x + label_width + 8, note_y),
            )
        for category, group_note, rect in titles:
            placed = rect.move(overlay.left, overlay.top - scroll)
            if placed.top < viewport.top or placed.bottom > viewport.bottom:
                continue
            self._text(
                surface,
                category,
                self.group_title_font,
                TEXT,
                (placed.left + 8, placed.top + 8),
            )
            if group_note:
                label_width = self.group_title_font.size(category)[0]
                note = _fit_text(
                    group_note,
                    self.label_font,
                    max(0, placed.width - 16 - label_width - 8),
                )
                main_top, main_height = _ink_bounds(self.group_title_font, category)
                note_top, note_height = _ink_bounds(self.label_font, note)
                note_y = (
                    placed.top
                    + 8
                    + int(main_top + main_height - note_top - note_height)
                )
                self._text(
                    surface,
                    note,
                    self.label_font,
                    MUTED,
                    (placed.left + 8 + label_width + 8, note_y),
                )
            self.drawing.rect(
                surface,
                CARD_BORDER,
                (placed.left + 8, placed.bottom - 8, placed.width - 16, 1),
            )
        for index, rect in rows:
            placed = rect.move(overlay.left, overlay.top - scroll)
            if placed.top < viewport.top or placed.bottom > viewport.bottom:
                continue
            entry = self._studies[index]
            current = entry.id == state.game.id
            if index == self._catalog_index:
                self.drawing.rect(
                    surface,
                    CURRENT_TOKEN,
                    placed,
                    border_radius=8,
                )
            elif current:
                self.drawing.rect(
                    surface,
                    VARIATION_BAND,
                    placed,
                    border_radius=8,
                )
            self._text(
                surface,
                _fit_text(entry.title, self.body_font, placed.width - 16),
                self.body_font,
                ACCENT if current else TEXT,
                (placed.left + 8, placed.top + 8),
            )

    def draw(
        self,
        state: StudyState,
        engine: StudyEngineStatus,
    ) -> None:
        self.surface.fill(BACKGROUND)
        self._draw_header(self.surface, state, engine)
        self._draw_tree(self.surface, state)
        self._draw_buttons(self.surface, state, engine)
        self._draw_note_overlay(self.surface)
        self._draw_catalog(self.surface, state)

    def click(
        self,
        x: int,
        y: int,
        current_study_id: str = "",
    ) -> Optional[Tuple[str, ...]]:
        if self._catalog_open:
            overlay = self._catalog_rect()
            if self._catalog_group is None:
                for category, rect in self._catalog_group_buttons():
                    if rect.move(overlay.left, overlay.top).collidepoint(x, y):
                        self._enter_catalog_group(category)
                        return None
                self._catalog_open = False
                return None
            back = self._catalog_back_rect().move(overlay.left, overlay.top)
            if back.collidepoint(x, y):
                self._catalog_group = None
                self._catalog_scroll = 0
                return None
            viewport = self._catalog_viewport()
            for index, _ in self._catalog_content()[0]:
                row = self._catalog_row(index)
                if viewport.collidepoint(x, y) and row.collidepoint(x, y):
                    self._catalog_open = False
                    return ("study", self._studies[index].id)
            self._catalog_open = False
            return None
        if self._note_open:
            self._note_open = False
            return None
        if CATALOG_BUTTON.collidepoint(x, y):
            self.toggle_catalog(current_study_id)
            return None
        if ENGINE_TOGGLE.collidepoint(x, y):
            return ("continuous",)
        if DEPTH_MINUS.collidepoint(x, y):
            return ("depth", "-1")
        if DEPTH_PLUS.collidepoint(x, y):
            return ("depth", "1")
        if self._buttons["previous"].collidepoint(x, y):
            return ("previous",)
        if self._buttons["next"].collidepoint(x, y):
            return ("next",)
        if self._buttons["undo"].collidepoint(x, y):
            return ("undo",)
        if self._buttons["redo"].collidepoint(x, y):
            return ("redo",)
        if self._buttons["return"].collidepoint(x, y):
            return ("return",)
        if self._buttons["reset"].collidepoint(x, y):
            return ("reset",)
        if self._buttons["engine"].collidepoint(x, y):
            return ("engine",)
        if (
            NOTE_LINE.collidepoint(x, y)
            and self._note_overflow
            and self._note_text
        ):
            return ("note",)
        if self._return_button_visible and RETURN_BUTTON.collidepoint(x, y):
            return ("follow",)
        if not TREE_VIEW.collidepoint(x, y):
            return None
        for rect, target_id in self._variation_rects:
            if rect.collidepoint(x, y):
                return ("select", target_id)
        for node_id, rect in self._row_rects.items():
            if rect.collidepoint(x, y):
                return ("select", node_id)
        return None

    def scroll(self, x: int, y: int, amount: int) -> None:
        if self._note_open:
            self.note_scroll = max(
                0,
                self.note_scroll - amount * NOTE_LINE_HEIGHT,
            )
        elif TREE_CARD.collidepoint(x, y):
            self.tree_scroll = max(
                0,
                self.tree_scroll - amount * ROW_HEIGHT * 2,
            )

    def scroll_page(self, direction: int) -> None:
        self.tree_scroll = max(
            0,
            self.tree_scroll + direction * (TREE_VIEW.height - ROW_HEIGHT),
        )

    def scroll_to_start(self) -> None:
        self.tree_scroll = 0

    def scroll_to_end(self) -> None:
        self.tree_scroll = 10**6

    def follow_current(self) -> None:
        self._follow_requested = True

    def toggle_note(self) -> None:
        if self._note_text:
            self._note_open = not self._note_open

    def close_note(self) -> None:
        self._note_open = False

    @property
    def catalog_open(self) -> bool:
        return self._catalog_open

    def _enter_catalog_group(self, category: str) -> None:
        self._catalog_group = category
        self._catalog_group_index = next(
            (
                index
                for index, (name, _) in enumerate(self._catalog_groups)
                if name == category
            ),
            0,
        )
        items = dict(self._catalog_groups).get(category, [])
        self._catalog_index = next(
            (index for index, entry in items if entry.id == self._catalog_current_id),
            items[0][0] if items else 0,
        )
        self._catalog_scroll = 0
        self._ensure_catalog_visible()

    def toggle_catalog(self, current_study_id: str) -> None:
        if self._catalog_open:
            self._catalog_open = False
            return
        if self._catalog_provider is not None:
            self.set_studies(self._catalog_provider())
        self._note_open = False
        self._catalog_open = True
        self._catalog_group = None
        self._catalog_current_id = current_study_id
        self._catalog_group_index = 0
        self._catalog_scroll = 0
        self._catalog_index = next(
            (
                index
                for index, entry in enumerate(self._studies)
                if entry.id == current_study_id
            ),
            0,
        )

    def move_catalog(self, delta: int) -> None:
        if not self._catalog_open:
            return
        if self._catalog_group is None:
            if not self._catalog_groups:
                return
            self._catalog_group_index = (
                self._catalog_group_index + delta
            ) % len(self._catalog_groups)
            return
        items = dict(self._catalog_groups).get(self._catalog_group, [])
        if not items:
            return
        ids = [index for index, _ in items]
        position = ids.index(self._catalog_index) if self._catalog_index in ids else 0
        self._catalog_index = ids[(position + delta) % len(ids)]
        self._ensure_catalog_visible()

    def choose_catalog(self) -> Optional[Tuple[str, str]]:
        if not self._catalog_open or not self._studies:
            return None
        if self._catalog_group is None:
            if not self._catalog_groups:
                return None
            self._enter_catalog_group(self._catalog_groups[self._catalog_group_index][0])
            return None
        entry = self._studies[self._catalog_index]
        self._catalog_open = False
        return ("study", entry.id)

    def close_catalog(self) -> None:
        self._catalog_open = False
        self._catalog_group = None

    def set_notice(self, message: str) -> None:
        self._notice = message

    def clear_notice(self) -> None:
        self._notice = ""

    def reset_for_study(self) -> None:
        self.tree_scroll = 0
        self.note_scroll = 0
        self._last_current = None
        self._last_comment = None
        self._follow_requested = True
        self._note_open = False
        self._catalog_open = False
        self._catalog_group = None
        self._notice = ""
