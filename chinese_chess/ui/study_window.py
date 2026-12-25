from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import pygame

from chinese_chess.study import StudyGame, StudySession, load_bundled_study

from .board import (
    BOARD_SURFACE_HEIGHT,
    BOARD_SURFACE_WIDTH,
    BoardPicture,
    BoardView,
)
from .drawing import Drawing
from .shell import WindowShell
from .study_panel import PANEL_HEIGHT, PANEL_WIDTH, StudyPanel


WINDOW_SIZE = (1200, 700)
BOARD_POSITION = (16, 12)
PANEL_POSITION = (BOARD_POSITION[0] + BOARD_SURFACE_WIDTH + 16, 12)
BACKGROUND = (58, 55, 50)
APP_ICON_PATH = Path(__file__).resolve().parent.parent.parent / "assets" / "app-icon.png"


class StudyApp:
    """Workspace for following a curated xiangqi composition."""

    def __init__(
        self,
        *,
        show_window: bool = True,
        game: Optional[StudyGame] = None,
    ) -> None:
        self.session = StudySession(game or load_bundled_study())
        self.shell = WindowShell(
            WINDOW_SIZE,
            icon_path=APP_ICON_PATH,
            show_window=show_window,
            on_scale_changed=self._on_scale_changed,
            caption="江湖排局 · 中国象棋",
        )
        self.drawing: Drawing = self.shell.drawing
        self.board = BoardView(self.drawing)
        self.panel = StudyPanel(self.drawing)

    @property
    def screen(self) -> pygame.Surface:
        return self.shell.screen

    @property
    def running(self) -> bool:
        return self.shell.running

    def _on_scale_changed(self, drawing: Drawing) -> None:
        self.drawing = drawing
        self.board.update_drawing(drawing)
        self.panel.update_drawing(drawing)

    def _logical_point(
        self,
        physical: Tuple[int, int],
    ) -> Tuple[int, int]:
        return self.drawing.point_logical(physical)

    def _apply(self, action: Tuple[str, ...]) -> None:
        kind = action[0]
        if kind == "select" and len(action) == 2:
            self.session.select(action[1])
        elif kind == "previous":
            self.session.previous()
        elif kind == "next":
            self.session.next()
        elif kind == "reset":
            self.session.reset()
        elif kind == "follow":
            self.panel.follow_current()

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_LEFT:
                self.session.previous()
            elif event.key in (pygame.K_RIGHT, pygame.K_SPACE):
                self.session.next()
            elif event.key == pygame.K_PAGEUP:
                self.panel.scroll_page(-1)
            elif event.key == pygame.K_PAGEDOWN:
                self.panel.scroll_page(1)
            elif event.key == pygame.K_HOME:
                self.panel.scroll_to_start()
            elif event.key == pygame.K_END:
                self.panel.scroll_to_end()
            return
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            x, y = self._logical_point(event.pos)
            panel_x = x - PANEL_POSITION[0]
            panel_y = y - PANEL_POSITION[1]
            if 0 <= panel_x < PANEL_WIDTH and 0 <= panel_y < PANEL_HEIGHT:
                action = self.panel.click(panel_x, panel_y)
                if action is not None:
                    self._apply(action)
            return
        if event.type == pygame.MOUSEWHEEL:
            x, y = self._logical_point(pygame.mouse.get_pos())
            panel_x = x - PANEL_POSITION[0]
            panel_y = y - PANEL_POSITION[1]
            if 0 <= panel_x < PANEL_WIDTH and 0 <= panel_y < PANEL_HEIGHT:
                self.panel.scroll(panel_x, panel_y, event.y)

    def draw(self) -> None:
        state = self.session.state()
        self.board.present(
            BoardPicture(
                position=state.position,
                selected=None,
                selected_targets=(),
                last_move=state.last_move,
                flipped=False,
            )
        )
        now_ms = int(self.shell.current_time() * 1000)
        self.board.draw(now_ms)
        self.panel.draw(
            state.game,
            state.current.id,
            state.can_previous,
            state.can_next,
            state.can_reset,
        )
        self.screen.fill(BACKGROUND)
        self.drawing.blit(
            self.screen,
            self.board.screen,
            BOARD_POSITION,
        )
        self.drawing.blit(
            self.screen,
            self.panel.surface,
            PANEL_POSITION,
        )

    def _frame(self) -> None:
        self.draw()

    def run(self) -> None:
        try:
            self.shell.run(self.handle_event, self._frame)
        finally:
            self.shell.close()
            pygame.quit()
