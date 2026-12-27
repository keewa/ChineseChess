from __future__ import annotations

from typing import Optional, Sequence, Tuple

import pygame

from chinese_chess.core.layout import BOARD_WIDTH
from chinese_chess.core.layout import parse_square
from chinese_chess.paths import APP_ICON_PATH
from chinese_chess.core.position import Move, Position
from chinese_chess.study import StudyCatalog, StudyEntry, StudyGame, StudySession
from chinese_chess.study.engine import StudyEngine

from .board import (
    BOARD_SURFACE_HEIGHT,
    BOARD_SURFACE_WIDTH,
    _MoveStep,
    BoardPicture,
    BoardView,
)
from .drawing import Drawing
from .shell import WindowShell
from .sound import SoundBank
from .study_panel import PANEL_HEIGHT, PANEL_WIDTH, StudyPanel
from .workspace import (
    BOARD_POSITION,
    BOARD_SURFACE_WIDTH,
    PANEL_TOP,
    WINDOW_HEIGHT,
    WORKSPACE_GAP,
    WORKSPACE_MARGIN,
)


WINDOW_SIZE = (
    BOARD_POSITION[0]
    + BOARD_SURFACE_WIDTH
    + WORKSPACE_GAP
    + PANEL_WIDTH
    + WORKSPACE_MARGIN,
    WINDOW_HEIGHT,
)
PANEL_POSITION = (
    BOARD_POSITION[0] + BOARD_SURFACE_WIDTH + WORKSPACE_GAP,
    PANEL_TOP,
)
BACKGROUND = (58, 55, 50)


class StudyApp:
    """Workspace for following a curated xiangqi composition."""

    def __init__(
        self,
        *,
        show_window: bool = True,
        game: Optional[StudyGame] = None,
        catalog: Optional[StudyCatalog] = None,
    ) -> None:
        self.catalog = catalog or StudyCatalog.bundled()
        if game is None:
            if not self.catalog.entries:
                raise ValueError("没有可显示的棋局")
            game = self.catalog.load(self.catalog.entries[0].id)
        self.session = StudySession(game)
        self.shell = WindowShell(
            WINDOW_SIZE,
            icon_path=APP_ICON_PATH,
            show_window=show_window,
            on_scale_changed=self._on_scale_changed,
            caption="棋局研习 · 中国象棋",
        )
        self.drawing: Drawing = self.shell.drawing
        self.board = BoardView(self.drawing)
        self.panel = StudyPanel(
            self.drawing,
            self.catalog.entries,
            catalog_provider=self._refresh_catalog,
        )
        self.sound = SoundBank()
        self.engine = StudyEngine()
        self.selected_square: Optional[int] = None
        self.selected_targets: Sequence[Move] = ()

    def _refresh_catalog(self) -> Sequence[StudyEntry]:
        self.catalog = self.catalog.refresh()
        return self.catalog.entries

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

    def _animate_move(
        self,
        move: Move,
        base_position: Position,
        forward: bool,
    ) -> None:
        self.board.enqueue_move(
            move,
            base_position,
            forward,
            int(self.shell.current_time() * 1000),
        )

    def _apply(self, action: Tuple[str, ...]) -> None:
        kind = action[0]
        changed = False
        animated_transition = False
        if kind != "study":
            self.panel.clear_notice()
        if kind == "continuous":
            self._clear_selection()
            self.engine.toggle_continuous(
                self.session.state().rule_history,
            )
            return
        if kind == "depth" and len(action) == 2:
            try:
                delta = int(action[1])
            except ValueError:
                return
            self.engine.change_depth(delta, self.shell.current_time())
            return
        if kind == "engine":
            self._clear_selection()
            status = self.engine.status()
            if status.searching or status.continuous:
                self.engine.stop()
            else:
                self.engine.request_move(
                    self.session.state().rule_history,
                )
            return
        if kind not in ("note", "follow"):
            self.engine.interrupt(clear_score=False)
        if kind == "study" and len(action) == 2:
            self.panel.close_catalog()
            if action[1] == self.session.game.id:
                self.panel.clear_notice()
                return
            try:
                game = self.catalog.load(action[1])
            except Exception:
                self.panel.set_notice("无法载入所选棋局，仍保留当前棋局")
                return
            self.session = StudySession(game)
            self.engine.reset_scores()
            self.panel.reset_for_study()
            changed = True
        elif kind == "select" and len(action) == 2:
            changed = self.session.select(action[1])
        elif kind == "previous":
            before = self.session.state()
            changed = self.session.previous()
            if changed:
                assert before.last_move is not None
                after = self.session.state()
                self._animate_move(
                    before.last_move,
                    after.position,
                    False,
                )
                animated_transition = True
        elif kind == "next":
            before = self.session.state()
            changed = self.session.next()
            if changed:
                after = self.session.state()
                assert after.last_move is not None
                self._animate_move(
                    after.last_move,
                    before.position,
                    True,
                )
                animated_transition = True
        elif kind == "undo":
            before = self.session.state()
            changed = self.session.undo_free()
            if changed:
                assert before.last_move is not None
                after = self.session.state()
                self._animate_move(
                    before.last_move,
                    after.position,
                    False,
                )
                animated_transition = True
        elif kind == "redo":
            before = self.session.state()
            changed = self.session.redo_free()
            if changed:
                after = self.session.state()
                assert after.last_move is not None
                self._animate_move(
                    after.last_move,
                    before.position,
                    True,
                )
                animated_transition = True
        elif kind == "return":
            changed = self.session.return_to_line()
        elif kind == "reset":
            changed = self.session.reset()
        elif kind == "follow":
            self.panel.follow_current()
        elif kind == "note":
            self.panel.toggle_note()
        if changed and not animated_transition:
            self.board.reset()
        if changed:
            self._clear_selection()
            self.engine.restore_score(self.session.state().rule_history)

    def _clear_selection(self) -> None:
        self.selected_square = None
        self.selected_targets = ()

    def _handle_board_click(self, row: int, col: int) -> None:
        self.engine.interrupt(clear_score=True)
        square = row * BOARD_WIDTH + col
        for move in self.selected_targets:
            if move.to_square != square:
                continue
            now_ms = int(self.shell.current_time() * 1000)
            result = self.session.play_move(
                move.from_square,
                move.to_square,
            )
            self._clear_selection()
            if result is not None:
                self.board.append_live_move(
                    result.move,
                    result.captured_piece,
                    result.before_position,
                    now_ms,
                )
                sound = "capture" if result.captured_piece is not None else "move"
                self.board.schedule_sound(
                    sound,
                    self.board.latest_move_arrival_ms(now_ms),
                )
            return
        targets = self.session.legal_targets(square)
        if targets:
            self.selected_square = square
            self.selected_targets = targets
        else:
            self._clear_selection()

    def _apply_engine_move(self, coordinate: str) -> None:
        try:
            from_square = parse_square(coordinate[:2])
            to_square = parse_square(coordinate[2:])
        except (ValueError, IndexError):
            self.engine.report_error("引擎返回了无效着法")
            return
        now_ms = int(self.shell.current_time() * 1000)
        result = self.session.play_move(
            from_square,
            to_square,
            by_engine=True,
        )
        self._clear_selection()
        if result is None:
            self.engine.report_error("引擎返回了无效着法")
            return
        self.board.append_live_move(
            result.move,
            result.captured_piece,
            result.before_position,
            now_ms,
        )
        sound = "capture" if result.captured_piece is not None else "move"
        self.board.schedule_sound(
            sound,
            self.board.latest_move_arrival_ms(now_ms),
        )

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.KEYDOWN:
            if self.panel.catalog_open:
                if event.key in (pygame.K_ESCAPE, pygame.K_TAB):
                    self.panel.close_catalog()
                elif event.key == pygame.K_UP:
                    self.panel.move_catalog(-1)
                elif event.key == pygame.K_DOWN:
                    self.panel.move_catalog(1)
                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    action = self.panel.choose_catalog()
                    if action is not None:
                        self._apply(action)
                return
            if event.key == pygame.K_TAB:
                self.panel.toggle_catalog(self.session.game.id)
                return
            if event.key == pygame.K_ESCAPE:
                self.panel.close_note()
            elif event.key == pygame.K_z and event.mod & pygame.KMOD_CTRL:
                self._apply(
                    ("redo",) if event.mod & pygame.KMOD_SHIFT else ("undo",)
                )
            elif event.key == pygame.K_y and event.mod & pygame.KMOD_CTRL:
                self._apply(("redo",))
            elif event.key == pygame.K_r:
                self._apply(("reset",))
            elif event.key == pygame.K_LEFT:
                self._apply(("previous",))
            elif event.key in (pygame.K_RIGHT, pygame.K_SPACE):
                self._apply(("next",))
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
            if self.panel.catalog_open:
                if 0 <= panel_x < PANEL_WIDTH and 0 <= panel_y < PANEL_HEIGHT:
                    action = self.panel.click(
                        panel_x,
                        panel_y,
                        self.session.game.id,
                    )
                    if action is not None:
                        self._apply(action)
                else:
                    self.panel.close_catalog()
                return
            if 0 <= panel_x < PANEL_WIDTH and 0 <= panel_y < PANEL_HEIGHT:
                action = self.panel.click(
                    panel_x,
                    panel_y,
                    self.session.game.id,
                )
                if action is not None:
                    self._apply(action)
            else:
                square = self.board.square_at(
                    x - BOARD_POSITION[0],
                    y - BOARD_POSITION[1],
                )
                if square is not None:
                    self._handle_board_click(*square)
            return
        if event.type == pygame.MOUSEWHEEL:
            if self.panel.catalog_open:
                self.panel.scroll_catalog(event.y)
                return
            x, y = self._logical_point(pygame.mouse.get_pos())
            panel_x = x - PANEL_POSITION[0]
            panel_y = y - PANEL_POSITION[1]
            if 0 <= panel_x < PANEL_WIDTH and 0 <= panel_y < PANEL_HEIGHT:
                self.panel.scroll(panel_x, panel_y, event.y)

    def draw(self) -> None:
        state = self.session.state()
        selected = (
            divmod(self.selected_square, BOARD_WIDTH)
            if self.selected_square is not None
            else None
        )
        self.board.present(
            BoardPicture(
                position=state.position,
                selected=selected,
                selected_targets=self.selected_targets,
                last_move=state.last_move,
                flipped=False,
            )
        )
        now_ms = int(self.shell.current_time() * 1000)
        for sound_kind in self.board.draw(now_ms):
            self.sound.play(sound_kind)
        self.panel.draw(state, self.engine.status())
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
        state = self.session.state()
        move = self.engine.poll(
            state.rule_history,
            self.shell.current_time(),
        )
        if move is not None:
            self._apply_engine_move(move)
        self.draw()

    def run(self) -> None:
        try:
            self.shell.run(self.handle_event, self._frame)
        finally:
            self.engine.close()
            self.shell.close()
            pygame.quit()
