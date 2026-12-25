from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import pygame

from chinese_chess.core.layout import BLACK, RED
from chinese_chess.study import StudyGame, StudyNode

from .drawing import Drawing, ScaledFont


PANEL_WIDTH = 566
PANEL_HEIGHT = 676

BACKGROUND = (232, 225, 211)
CARD = (244, 239, 227)
CARD_BORDER = (190, 181, 164)
TEXT = (38, 36, 34)
MUTED = (101, 94, 84)
ACCENT = (139, 54, 43)
CURRENT_TOKEN = (218, 191, 157)
VARIATION_BAND = (237, 228, 212)
BUTTON = (220, 211, 195)
BUTTON_DISABLED = (230, 224, 212)

TITLE_POS = (20, 14)
EDITION_POS = (20, 51)
RESULT_POS = (20, 86)
HEADER_DIVIDER_Y = 108

TREE_CARD = pygame.Rect(16, 116, PANEL_WIDTH - 32, 330)
TREE_VIEW = pygame.Rect(28, 150, PANEL_WIDTH - 64, 284)
SECTION_HEADER_HEIGHT = 25
ROW_HEIGHT = 26
SECTION_GAP = 7

COMMENT_CARD = pygame.Rect(16, 456, PANEL_WIDTH - 32, 136)
COMMENT_VIEW = pygame.Rect(30, 494, PANEL_WIDTH - 68, 88)

BUTTON_Y = 604
BUTTON_WIDTH = 112
BUTTON_HEIGHT = 40
BUTTON_GAP = 16
BUTTON_LEFT = 20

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


@dataclass(frozen=True)
class _Section:
    title: str
    node_ids: Tuple[str, ...]
    is_variation: bool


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


@dataclass(frozen=True)
class _SectionLayout:
    title: str
    top: int
    bottom: int
    is_variation: bool
    labels: Tuple[_LabelLayout, ...]
    tokens: Tuple[_TokenLayout, ...]


class StudyPanel:
    """Compact study scoresheet with clickable moves and clearly grouped lines."""

    def __init__(self, drawing: Drawing) -> None:
        self.tree_scroll = 0
        self.comment_scroll = 0
        self._row_rects: Dict[str, pygame.Rect] = {}
        self._comment_lines: List[str] = []
        self._last_current: Optional[str] = None
        self._last_comment: Optional[Tuple[str, str]] = None
        self._follow_requested = True
        self._return_button_visible = False
        self._buttons: Dict[str, pygame.Rect] = {
            "previous": pygame.Rect(
                BUTTON_LEFT,
                BUTTON_Y,
                BUTTON_WIDTH,
                BUTTON_HEIGHT,
            ),
            "next": pygame.Rect(
                BUTTON_LEFT + BUTTON_WIDTH + BUTTON_GAP,
                BUTTON_Y,
                BUTTON_WIDTH,
                BUTTON_HEIGHT,
            ),
            "reset": pygame.Rect(
                BUTTON_LEFT + (BUTTON_WIDTH + BUTTON_GAP) * 2,
                BUTTON_Y,
                BUTTON_WIDTH,
                BUTTON_HEIGHT,
            ),
        }
        self.update_drawing(drawing)

    def update_drawing(self, drawing: Drawing) -> None:
        self.drawing = drawing
        self.ui_scale = drawing.scale
        self.title_font = drawing.font(29, bold=True)
        self.heading_font = drawing.font(15, bold=True)
        self.body_font = drawing.font(16)
        self.label_font = drawing.font(14)
        self.small_font = drawing.font(14)
        self.result_font = drawing.font(18, bold=True)
        self.button_font = drawing.font(17, bold=True)
        self.surface = drawing.new_surface((PANEL_WIDTH, PANEL_HEIGHT))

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
        first_line, first_branches = self._trace_line(game, game.root_id)
        sections = [
            _Section(
                title="共同着法" if first_branches else "主变",
                node_ids=tuple(first_line),
                is_variation=False,
            )
        ]
        variation_index = 0

        def add_children(
            children: Sequence[str],
            in_variation: bool,
        ) -> None:
            nonlocal variation_index
            for index, child_id in enumerate(children):
                line, next_children = self._trace_line(game, child_id)
                is_variation = in_variation or index > 0
                if index == 0:
                    title = "续着" if in_variation else "主变"
                else:
                    title = "变着 " + chr(ord("A") + variation_index)
                    variation_index += 1
                sections.append(
                    _Section(
                        title=title,
                        node_ids=tuple(line),
                        is_variation=is_variation,
                    )
                )
                if next_children:
                    add_children(next_children, is_variation)

        if first_branches:
            add_children(first_branches, False)
        return sections

    def _layout(
        self,
        game: StudyGame,
    ) -> Tuple[List[_SectionLayout], Dict[str, pygame.Rect]]:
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
                for column, round_number in enumerate(rounds[index:index + 2]):
                    x = column * (column_width + 8)
                    y = cursor
                    labels.append(_LabelLayout("{}.".format(round_number), x, y))
                    round_nodes = by_round[round_number]
                    red = round_nodes.get(RED)
                    black = round_nodes.get(BLACK)
                    if red is None:
                        labels.append(_LabelLayout("…", x + 34, y))
                    else:
                        tokens.append(
                            _TokenLayout(
                                node_id=red.id,
                                text=red.notation or "",
                                x=x + 32,
                                y=y,
                                width=72,
                                is_red=True,
                            )
                        )
                        offsets[red.id] = pygame.Rect(
                            x + 32,
                            y,
                            72,
                            ROW_HEIGHT,
                        )
                    if black is not None:
                        tokens.append(
                            _TokenLayout(
                                node_id=black.id,
                                text=black.notation or "",
                                x=x + 132,
                                y=y,
                                width=72,
                                is_red=False,
                            )
                        )
                        offsets[black.id] = pygame.Rect(
                            x + 132,
                            y,
                            72,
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
                    labels=tuple(labels),
                    tokens=tuple(tokens),
                )
            )
        return sections, offsets

    def _draw_header(self, surface: pygame.Surface, game: StudyGame) -> None:
        self._text(surface, game.title, self.title_font, TEXT, TITLE_POS)
        edition = "{} · {}".format(game.edition.work, game.edition.version)
        self._text(
            surface,
            _fit_text(edition, self.small_font, 520),
            self.small_font,
            MUTED,
            EDITION_POS,
        )
        result = "谱载结论：{}（{}）".format(
            game.claimed_result,
            game.result_source,
        )
        self._text(
            surface,
            _fit_text(result, self.result_font, 520),
            self.result_font,
            ACCENT,
            RESULT_POS,
        )
        self.drawing.line(
            surface,
            CARD_BORDER,
            (20, HEADER_DIVIDER_Y),
            (PANEL_WIDTH - 20, HEADER_DIVIDER_Y),
            1,
        )

    def _current_is_visible(
        self,
        current_id: str,
        offsets: Dict[str, pygame.Rect],
    ) -> bool:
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
        game: StudyGame,
        current_id: str,
    ) -> None:
        self.drawing.rect(surface, CARD, TREE_CARD, 1, border_radius=10)
        self.drawing.rect(surface, CARD_BORDER, TREE_CARD, 1, border_radius=10)
        self._text(
            surface,
            "棋谱",
            self.heading_font,
            TEXT,
            (TREE_CARD.left + 14, TREE_CARD.top + 11),
        )

        sections, offsets = self._layout(game)
        content_height = max(
            (section.bottom for section in sections),
            default=0,
        )
        max_scroll = max(0, content_height - TREE_VIEW.height)
        if current_id != self._last_current:
            self._last_current = current_id
            self._follow_requested = True
            self.comment_scroll = 0
        if self._follow_requested:
            self._follow_current(current_id, offsets, max_scroll)
            self._follow_requested = False
        else:
            self.tree_scroll = max(0, min(max_scroll, self.tree_scroll))
        self._return_button_visible = not self._current_is_visible(
            current_id,
            offsets,
        )

        self._row_rects.clear()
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
                ACCENT if section.is_variation else (157, 132, 102),
                pygame.Rect(TREE_VIEW.left, section_top + 2, 3, 20),
                border_radius=1,
            )
            self._text(
                surface,
                section.title,
                self.heading_font,
                ACCENT if section.is_variation else MUTED,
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
                else:
                    color = ACCENT if token.is_red else TEXT
                self._text(
                    surface,
                    token.text,
                    self.body_font,
                    color,
                    (rect.left + 3, top + 1),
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
        surface.set_clip(previous_clip)

        if self._return_button_visible:
            self.drawing.rect(surface, BUTTON, RETURN_BUTTON, 1, border_radius=7)
            self.drawing.rect(surface, CARD_BORDER, RETURN_BUTTON, 1, border_radius=7)
            label = "回到当前"
            width, height = self.small_font.size(label)
            self._text(
                surface,
                label,
                self.small_font,
                ACCENT,
                (
                    RETURN_BUTTON.centerx - width // 2,
                    RETURN_BUTTON.centery - height // 2,
                ),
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

    def _draw_comment(
        self,
        surface: pygame.Surface,
        game: StudyGame,
        current_id: str,
    ) -> None:
        self.drawing.rect(surface, CARD, COMMENT_CARD, 1, border_radius=10)
        self.drawing.rect(surface, CARD_BORDER, COMMENT_CARD, 1, border_radius=10)
        node = game.nodes[current_id]
        heading = "评注"
        if node.comment is not None:
            heading += " · " + node.comment.attribution
        self._text(
            surface,
            heading,
            self.heading_font,
            TEXT,
            (COMMENT_CARD.left + 14, COMMENT_CARD.top + 10),
        )
        key = (
            (node.comment.attribution, node.comment.text)
            if node.comment is not None
            else None
        )
        if key != self._last_comment:
            self.comment_scroll = 0
            self._last_comment = key
            self._comment_lines = (
                ["此节点没有评注。"]
                if node.comment is None
                else _wrapped_lines(
                    node.comment.text,
                    self.body_font,
                    COMMENT_VIEW.width,
                )
            )
        line_height = 24
        max_scroll = max(
            0,
            len(self._comment_lines) * line_height - COMMENT_VIEW.height,
        )
        self.comment_scroll = max(0, min(max_scroll, self.comment_scroll))
        previous_clip = surface.get_clip()
        surface.set_clip(self.drawing.rect_px(COMMENT_VIEW))
        for index, line in enumerate(self._comment_lines):
            top = COMMENT_VIEW.top + index * line_height - self.comment_scroll
            if COMMENT_VIEW.top <= top < COMMENT_VIEW.bottom:
                self._text(
                    surface,
                    line,
                    self.body_font,
                    MUTED if node.comment is None else TEXT,
                    (COMMENT_VIEW.left, top),
                )
        surface.set_clip(previous_clip)

    def _draw_buttons(
        self,
        surface: pygame.Surface,
        can_previous: bool,
        can_next: bool,
        can_reset: bool,
    ) -> None:
        labels = (
            ("previous", "上一步", can_previous),
            ("next", "下一步", can_next),
            ("reset", "复位本局", can_reset),
        )
        for action, label, enabled in labels:
            rect = self._buttons[action]
            self.drawing.rect(
                surface,
                BUTTON if enabled else BUTTON_DISABLED,
                rect,
                1,
                border_radius=8,
            )
            self.drawing.rect(
                surface,
                CARD_BORDER if enabled else (220, 214, 202),
                rect,
                1,
                border_radius=8,
            )
            width, height = self.button_font.size(label)
            self._text(
                surface,
                label,
                self.button_font,
                TEXT if enabled else (160, 153, 141),
                (
                    rect.centerx - width // 2,
                    rect.centery - height // 2,
                ),
            )

    def draw(
        self,
        game: StudyGame,
        current_id: str,
        can_previous: bool,
        can_next: bool,
        can_reset: bool,
    ) -> None:
        self.surface.fill(BACKGROUND)
        self._draw_header(self.surface, game)
        self._draw_tree(self.surface, game, current_id)
        self._draw_comment(self.surface, game, current_id)
        self._draw_buttons(
            self.surface,
            can_previous,
            can_next,
            can_reset,
        )

    def click(self, x: int, y: int) -> Optional[Tuple[str, ...]]:
        if self._buttons["previous"].collidepoint(x, y):
            return ("previous",)
        if self._buttons["next"].collidepoint(x, y):
            return ("next",)
        if self._buttons["reset"].collidepoint(x, y):
            return ("reset",)
        if self._return_button_visible and RETURN_BUTTON.collidepoint(x, y):
            return ("follow",)
        if not TREE_VIEW.collidepoint(x, y):
            return None
        for node_id, rect in self._row_rects.items():
            if rect.collidepoint(x, y):
                return ("select", node_id)
        return None

    def scroll(self, x: int, y: int, amount: int) -> None:
        if TREE_CARD.collidepoint(x, y):
            self.tree_scroll = max(
                0,
                self.tree_scroll - amount * ROW_HEIGHT * 2,
            )
        elif COMMENT_CARD.collidepoint(x, y):
            self.comment_scroll = max(
                0,
                self.comment_scroll - amount * 42,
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
