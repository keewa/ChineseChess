from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pygame

from .engine_client import EngineClient, EngineEvent
from .layout import BLACK, BOARD_HEIGHT, BOARD_WIDTH, PIECES_PER_SIDE, RED
from .notation import ChineseMove, translate_move, translate_move_sequence
from .position import Move, Position, START_FEN
from .search import MATE_SCORE
from .layout import iter_bits
from .sound import SoundBank
from .sound_wood import SoundBank as WoodSoundBank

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
PANEL_RIGHT = PANEL_LEFT + 440
WINDOW_WIDTH = PANEL_RIGHT + 30
WINDOW_HEIGHT = 700
PANEL_TOP = BOARD_TOP - BOARD_FRAME_MARGIN
PANEL_BOTTOM = BOARD_BOTTOM + BOARD_FRAME_MARGIN
CONTROL_RIGHT = PANEL_RIGHT - 16
CONTROL_TOP = 53
CONTROL_HEIGHT = 34
HEADER_CENTER = CONTROL_TOP + CONTROL_HEIGHT // 2
SOUND_BUTTON_WIDTH = 64
SOUND_BUTTON_GAP = 8
DEPTH_BUTTON_WIDTH = 30
DEPTH_VALUE_WIDTH = 40
DEPTH_CONTROL_GAP = 6
PIECE_RADIUS = 25
PIECE_SUPERSAMPLE = 4
PIECE_SPRITE_PADDING = 4
SELECTED_PIECE_SCALE = 1.22
DEFAULT_SEARCH_DEPTH = 3
MIN_SEARCH_DEPTH = 1
MAX_SEARCH_DEPTH = 6

RED_PIECE_TEXT = ("帅", "仕", "相", "马", "车", "炮", "兵")
BLACK_PIECE_TEXT = ("将", "士", "象", "马", "车", "炮", "卒")

BACKGROUND = (28, 32, 40)
WOOD = (226, 197, 139)
WOOD_DARK = (105, 73, 43)
PANEL = (216, 210, 200)
PANEL_ELEVATED = (232, 226, 215)
PANEL_BORDER = (179, 173, 164)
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
SCORE_RED_BG = (240, 220, 216)
SCORE_RED_TEXT = PANEL_RED_TEXT
SCORE_BLACK_BG = PANEL_ELEVATED
SCORE_BLACK_TEXT = TEXT
SCORE_EVEN_BG = (224, 219, 211)
APP_ICON_PATH = Path(__file__).resolve().parent.parent / "assets" / "app-icon.png"


def _font(size: int, bold: bool = False) -> pygame.font.Font:
    for name in (
        "microsoftyahei",
        "simhei",
        "notosanscjksc",
        "wenquanyizenhei",
    ):
        path = pygame.font.match_font(name, bold=bold)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.SysFont(None, size, bold=bold)


def _square_center(row: int, col: int) -> Tuple[int, int]:
    return (
        BOARD_LEFT + col * CELL_SIZE,
        BOARD_TOP + (BOARD_HEIGHT - 1 - row) * CELL_SIZE,
    )


def _screen_to_square(x: int, y: int) -> Optional[Tuple[int, int]]:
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


class ChessApp:
    def __init__(
        self,
        engine: Optional[EngineClient] = None,
        show_window: bool = True,
        sound: Optional[SoundBank] = None,
        sound_style: str = "classic",
    ) -> None:
        pygame.init()
        if APP_ICON_PATH.exists():
            pygame.display.set_icon(pygame.image.load(str(APP_ICON_PATH)))
        pygame.display.set_caption("中国象棋")
        flags = 0 if show_window else pygame.HIDDEN
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), flags)
        self.clock = pygame.time.Clock()
        self.title_font = _font(26, bold=True)
        self.body_font = _font(20)
        self.small_font = _font(16)
        self.piece_highres_font = _font(32 * PIECE_SUPERSAMPLE, bold=True)
        self.effect_layer = pygame.Surface(
            (WINDOW_WIDTH, WINDOW_HEIGHT),
            pygame.SRCALPHA,
        )
        self.piece_sprites = self._build_piece_sprites()
        self.engine = engine if engine is not None else EngineClient()
        self.sound_styles = {
            "classic": sound if sound is not None else SoundBank(),
            "wood": sound if sound is not None else WoodSoundBank(),
        }
        self.sound_style = sound_style if sound_style in self.sound_styles else "classic"
        self.sound = self.sound_styles[self.sound_style]
        self.running = True
        self.search_depth = DEFAULT_SEARCH_DEPTH

        self.depth_plus_button = pygame.Rect(
            CONTROL_RIGHT - DEPTH_BUTTON_WIDTH,
            CONTROL_TOP,
            DEPTH_BUTTON_WIDTH,
            CONTROL_HEIGHT,
        )
        self.depth_value_box = pygame.Rect(
            self.depth_plus_button.left - DEPTH_CONTROL_GAP - DEPTH_VALUE_WIDTH,
            CONTROL_TOP,
            DEPTH_VALUE_WIDTH,
            CONTROL_HEIGHT,
        )
        self.depth_minus_button = pygame.Rect(
            self.depth_value_box.left - DEPTH_CONTROL_GAP - DEPTH_BUTTON_WIDTH,
            CONTROL_TOP,
            DEPTH_BUTTON_WIDTH,
            CONTROL_HEIGHT,
        )
        depth_label_width = self.small_font.size("深度")[0]
        self.depth_label_pos = (
            self.depth_minus_button.left - 10 - depth_label_width,
            HEADER_CENTER - self.small_font.get_height() // 2,
        )
        self.sound_wood_button = pygame.Rect(
            self.depth_label_pos[0] - 16 - SOUND_BUTTON_WIDTH,
            CONTROL_TOP,
            SOUND_BUTTON_WIDTH,
            CONTROL_HEIGHT,
        )
        self.sound_classic_button = pygame.Rect(
            self.sound_wood_button.left - SOUND_BUTTON_GAP - SOUND_BUTTON_WIDTH,
            CONTROL_TOP,
            SOUND_BUTTON_WIDTH,
            CONTROL_HEIGHT,
        )
        button_top = PANEL_BOTTOM - 59
        self.undo_button = pygame.Rect(PANEL_LEFT, button_top, 112, 42)
        self.reset_button = pygame.Rect(
            PANEL_LEFT + 124,
            button_top,
            112,
            42,
        )
        self.stop_button = pygame.Rect(
            PANEL_LEFT + 248,
            button_top,
            112,
            42,
        )
        self.reset_game()

    def reset_game(self) -> None:
        self.engine.cancel_search()
        self.position = Position.from_fen(START_FEN)
        self.legal_moves = self.position.legal_moves()
        self.history: List[str] = []
        self.history_notation: List[ChineseMove] = []
        self.selected: Optional[Tuple[int, int]] = None
        self.selected_targets: List[Move] = []
        self.last_move: Optional[Move] = None
        self.awaiting_engine = False
        self.engine_info: Dict[str, object] = {}
        self.search_root_fen = START_FEN
        self.search_side = RED
        self.status = "红方走棋"

    def undo_move(self) -> None:
        if not self.history:
            return
        self.engine.cancel_search()
        self.awaiting_engine = False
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

        self.position = position
        self.legal_moves = position.legal_moves()
        self.history = history
        self.history_notation = notation
        self.selected = None
        self.selected_targets = []
        self.last_move = None
        self.engine_info = {}
        self.search_root_fen = position.fen()
        self.search_side = position.side
        self.status = "红方走棋"

    def handle_square_click(self, row: int, col: int) -> None:
        if self.awaiting_engine or self.position.side != RED:
            return
        clicked_index = row * BOARD_WIDTH + col
        for move in self.selected_targets:
            if move.to_square == clicked_index:
                self._play_human_move(move)
                return

        piece = self.position.piece_at(clicked_index)
        if piece is not None and piece // PIECES_PER_SIDE == RED:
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
        captured = self.position.piece_at(move.to_square) is not None
        notation = translate_move(self.position, move.coordinate())
        self.position.push(move)
        self.history.append(move.coordinate())
        self.history_notation.append(notation)
        self.last_move = move
        self.selected = None
        self.selected_targets = []
        self.legal_moves = self.position.legal_moves()

        if not self.legal_moves:
            self.sound.play("win")
            self.awaiting_engine = False
            self.status = "黑方无合法着法，红胜"
            return
        self.sound.play("capture" if captured else "move")
        self.awaiting_engine = True
        self.status = "引擎思考中"
        self.engine_info = {}
        self.search_root_fen = self.position.fen()
        self.search_side = self.position.side
        self.engine.start_search(self.history, depth=self.search_depth)

    def process_engine_events(self) -> None:
        for event in self.engine.poll_events():
            if event.kind == "info":
                if self.awaiting_engine:
                    info = _parse_info(event.line)
                    raw_pv = info.get("pv", [])
                    if raw_pv:
                        root = Position.from_fen(self.search_root_fen)
                        info["pv_cn"] = translate_move_sequence(root, raw_pv)
                    self.engine_info = info
            elif event.kind == "error":
                self.status = event.line.replace("info string error: ", "")
            elif event.kind == "bestmove":
                self._apply_engine_bestmove(event)

    def _apply_engine_bestmove(self, event: EngineEvent) -> None:
        if not self.awaiting_engine:
            return
        parts = event.line.split()
        if len(parts) < 2 or parts[1] == "none":
            self.sound.play("win")
            self.awaiting_engine = False
            self.status = "红方无合法着法，黑胜"
            return

        coordinate = parts[1]
        move = next(
            (move for move in self.legal_moves if move.coordinate() == coordinate),
            None,
        )
        if move is None:
            self.awaiting_engine = False
            self.status = "引擎返回了非法着法：{}".format(coordinate)
            return

        captured = self.position.piece_at(move.to_square) is not None
        notation = translate_move(self.position, coordinate)
        self.position.push(move)
        self.history.append(coordinate)
        self.history_notation.append(notation)
        self.last_move = move
        self.legal_moves = self.position.legal_moves()
        self.awaiting_engine = False
        if self.legal_moves:
            self.sound.play("capture" if captured else "move")
            self.status = "红方走棋"
        else:
            self.sound.play("win")
            self.status = "红方无合法着法，黑胜"

    def _set_sound_style(self, style: str) -> None:
        if style not in self.sound_styles:
            return
        self.sound_style = style
        self.sound = self.sound_styles[style]
        self.sound.play("move")

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.running = False
            elif event.key == pygame.K_r:
                self.reset_game()
            elif event.key == pygame.K_z and event.mod & pygame.KMOD_CTRL:
                self.undo_move()
            elif event.key == pygame.K_SPACE and self.awaiting_engine:
                self.status = "正在停止搜索"
                self.engine.cancel_search()
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.undo_button.collidepoint(event.pos):
                self.undo_move()
                return
            if self.reset_button.collidepoint(event.pos):
                self.reset_game()
                return
            if self.stop_button.collidepoint(event.pos) and self.awaiting_engine:
                self.status = "正在停止搜索"
                self.engine.cancel_search()
                return
            if self.depth_minus_button.collidepoint(event.pos):
                self.search_depth = max(MIN_SEARCH_DEPTH, self.search_depth - 1)
                return
            if self.depth_plus_button.collidepoint(event.pos):
                self.search_depth = min(MAX_SEARCH_DEPTH, self.search_depth + 1)
                return
            if self.sound_classic_button.collidepoint(event.pos):
                self._set_sound_style("classic")
                return
            if self.sound_wood_button.collidepoint(event.pos):
                self._set_sound_style("wood")
                return
            square = _screen_to_square(*event.pos)
            if square is not None:
                self.handle_square_click(*square)

    def draw(self) -> None:
        self.screen.fill(BACKGROUND)
        self._draw_board()
        self._draw_panel()

    def _draw_board(self) -> None:
        pygame.draw.rect(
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
            pygame.draw.line(
                self.screen,
                WOOD_DARK,
                (BOARD_LEFT, y),
                (BOARD_RIGHT, y),
                2,
            )
        for col in range(BOARD_WIDTH):
            x = BOARD_LEFT + col * CELL_SIZE
            if col in (0, BOARD_WIDTH - 1):
                pygame.draw.line(
                    self.screen,
                    WOOD_DARK,
                    (x, BOARD_TOP),
                    (x, BOARD_BOTTOM),
                    2,
                )
            else:
                pygame.draw.line(
                    self.screen,
                    WOOD_DARK,
                    (x, BOARD_TOP),
                    (x, BOARD_TOP + 4 * CELL_SIZE),
                    2,
                )
                pygame.draw.line(
                    self.screen,
                    WOOD_DARK,
                    (x, BOARD_TOP + 5 * CELL_SIZE),
                    (x, BOARD_BOTTOM),
                    2,
                )
        for row_a, row_b in ((0, 2), (7, 9)):
            pygame.draw.line(
                self.screen,
                WOOD_DARK,
                _square_center(row_a, 3),
                _square_center(row_b, 5),
                2,
            )
            pygame.draw.line(
                self.screen,
                WOOD_DARK,
                _square_center(row_a, 5),
                _square_center(row_b, 3),
                2,
            )
        river_y = BOARD_TOP + 4 * CELL_SIZE + CELL_SIZE // 2
        river = self.body_font.render("楚 河        汉 界", True, WOOD_DARK)
        self.screen.blit(
            river,
            river.get_rect(center=(BOARD_LEFT + 4 * CELL_SIZE, river_y)),
        )

        self.effect_layer.fill((0, 0, 0, 0))
        self._draw_last_move_marker(self.effect_layer)
        self._draw_move_hints(self.effect_layer)
        self._draw_selection_shadow(self.effect_layer)
        self.screen.blit(self.effect_layer, (0, 0))
        self._draw_pieces()

    def _draw_last_move_marker(self, layer: pygame.Surface) -> None:
        if self.last_move is None:
            return

        to_row, to_col = divmod(self.last_move.to_square, BOARD_WIDTH)
        target = _square_center(to_row, to_col)
        for radius, alpha in ((36, 18), (33, 30), (30, 48)):
            pygame.draw.circle(
                layer,
                HALO_WHITE + (alpha,),
                target,
                radius,
            )
        pygame.draw.circle(
            layer,
            HALO_WHITE + (190,),
            target,
            PIECE_RADIUS + 5,
            2,
        )

        from_row, from_col = divmod(self.last_move.from_square, BOARD_WIDTH)
        origin = _square_center(from_row, from_col)
        pygame.draw.circle(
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
        pygame.draw.polygon(layer, HALO_WHITE + (220,), star)

    def _draw_move_hints(self, layer: pygame.Surface) -> None:
        for move in self.selected_targets:
            row, col = divmod(move.to_square, BOARD_WIDTH)
            target = self.position.piece_at(move.to_square)
            if target is None:
                pygame.draw.circle(
                    layer,
                    HINT_GREEN + (HINT_DOT_ALPHA,),
                    _square_center(row, col),
                    HINT_DOT_RADIUS,
                )
            else:
                center = _square_center(row, col)
                for radius, alpha in ((33, 12), (30, 24), (27, 42)):
                    pygame.draw.circle(
                        layer,
                        HINT_RED + (alpha,),
                        center,
                        radius,
                    )
                pygame.draw.circle(
                    layer,
                    HINT_RED + (135,),
                    center,
                    PIECE_RADIUS + 3,
                    2,
                )

    def _draw_selection_shadow(self, layer: pygame.Surface) -> None:
        if self.selected is None:
            return
        center = _square_center(*self.selected)
        pygame.draw.ellipse(
            layer,
            (20, 10, 2, 48),
            pygame.Rect(
                center[0] - 22,
                center[1] + 10,
                44,
                16,
            ),
        )

    def _draw_pieces(self) -> None:
        selected_index = (
            self.selected[0] * BOARD_WIDTH + self.selected[1]
            if self.selected is not None
            else None
        )
        for piece, mask in enumerate(self.position.pieces):
            color = piece // PIECES_PER_SIDE
            piece_type = piece % PIECES_PER_SIDE
            for square_index in iter_bits(mask):
                if square_index == selected_index:
                    continue
                row, col = divmod(square_index, BOARD_WIDTH)
                center = _square_center(row, col)
                self._draw_piece(center, color, piece_type)

        if self.selected is not None:
            selected_index = self.selected[0] * BOARD_WIDTH + self.selected[1]
            piece = self.position.piece_at(selected_index)
            if piece is not None:
                color = piece // PIECES_PER_SIDE
                piece_type = piece % PIECES_PER_SIDE
                center = _square_center(*self.selected)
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
        surface = pygame.Surface((render_size, render_size), pygame.SRCALPHA)

        shadow_offset = round(3 * PIECE_SUPERSAMPLE)
        pygame.draw.circle(
            surface,
            (69, 44, 24, 105),
            (center + shadow_offset, center + shadow_offset + 2 * PIECE_SUPERSAMPLE),
            render_radius,
        )
        pygame.draw.circle(
            surface,
            (248, 234, 202),
            (center, center),
            render_radius,
        )
        pygame.draw.circle(
            surface,
            piece_color,
            (center, center),
            render_radius,
            max(4, round(3.2 * PIECE_SUPERSAMPLE)),
        )
        pygame.draw.circle(
            surface,
            (205, 174, 119),
            (center, center),
            round(render_radius * 0.88),
            max(2, round(1.4 * PIECE_SUPERSAMPLE)),
        )
        text = self.piece_highres_font.render(label, True, piece_color)
        surface.blit(text, text.get_rect(center=(center, center - PIECE_SUPERSAMPLE)))
        return pygame.transform.smoothscale(surface, (display_size, display_size))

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
        self.screen.blit(
            sprite,
            sprite.get_rect(center=center),
        )

    def _draw_panel(self) -> None:
        panel_rect = pygame.Rect(
            PANEL_LEFT - PANEL_MARGIN,
            PANEL_TOP,
            PANEL_RIGHT - PANEL_LEFT + PANEL_MARGIN,
            PANEL_BOTTOM - PANEL_TOP,
        )
        pygame.draw.rect(self.screen, PANEL, panel_rect, border_radius=12)
        pygame.draw.rect(
            self.screen,
            PANEL_BORDER,
            panel_rect,
            1,
            border_radius=12,
        )
        title = self.title_font.render("搜索信息", True, TEXT)
        self.screen.blit(
            title,
            title.get_rect(midleft=(PANEL_LEFT, HEADER_CENTER)),
        )
        self._draw_sound_control()
        self._draw_depth_control()
        self._draw_label("状态", self.status, 96)
        if self.engine_info:
            self._draw_score(146)
            self._draw_label("搜索", self._search_summary(), 224)
            pv_cn = self.engine_info.get("pv_cn", ())
            self._draw_notation(
                "推荐着法",
                pv_cn[:1],
                286,
            )
            self._draw_notation(
                "主变化",
                pv_cn[:4],
                348,
            )
        else:
            hint = self.body_font.render("走红方后显示引擎搜索信息", True, MUTED)
            self.screen.blit(hint, (PANEL_LEFT, 160))

        self._draw_notation(
            "最近着法",
            tuple(self.history_notation[-6:]) or (
                ChineseMove("尚未走棋", RED),
            ),
            455,
        )
        self._draw_button(
            self.undo_button,
            "悔棋",
            enabled=bool(self.history),
        )
        self._draw_button(self.reset_button, "重开 (R)")
        self._draw_button(self.stop_button, "停止 (空格)")

    def _score_display(self) -> Tuple[str, int, Tuple[int, int, int], Tuple[int, int, int]]:
        score = int(self.engine_info.get("score", 0))
        red_score = score if self.search_side == RED else -score
        if abs(red_score) >= MATE_SCORE - 1000:
            if red_score > 0:
                return "红方将死", 1, SCORE_RED_BG, SCORE_RED_TEXT
            return "黑方将死", -1, SCORE_BLACK_BG, SCORE_BLACK_TEXT
        points = red_score / 100
        if points > 0:
            return "红方优势 +{:.2f}".format(points), 1, SCORE_RED_BG, SCORE_RED_TEXT
        if points < 0:
            return "黑方优势 {:.2f}".format(points), -1, SCORE_BLACK_BG, SCORE_BLACK_TEXT
        return "均势 0.00", 0, SCORE_EVEN_BG, MUTED

    def _draw_score(self, top: int) -> None:
        self.screen.blit(
            self.small_font.render("局面评估", True, MUTED),
            (PANEL_LEFT, top),
        )
        text, _, background, foreground = self._score_display()
        badge = pygame.Rect(PANEL_LEFT, top + 23, 224, 34)
        pygame.draw.rect(self.screen, background, badge, border_radius=17)
        surface = self.body_font.render(text, True, foreground)
        self.screen.blit(surface, surface.get_rect(center=badge.center))

    def _search_summary(self) -> str:
        depth = self.engine_info.get("depth", "-")
        nodes = int(self.engine_info.get("nodes", 0))
        time_ms = int(self.engine_info.get("time", 0))
        if time_ms >= 1000:
            time_text = "{:.2f} 秒".format(time_ms / 1000)
        else:
            time_text = "{} 毫秒".format(time_ms)
        return "深度 {} · {:,} 节点 · {}".format(depth, nodes, time_text)

    def _draw_notation(
        self,
        label: str,
        moves: Sequence[ChineseMove],
        top: int,
    ) -> None:
        self.screen.blit(
            self.small_font.render(label, True, MUTED),
            (PANEL_LEFT, top),
        )
        x = PANEL_LEFT
        y = top + 24
        right_limit = PANEL_RIGHT - 16
        for move in moves:
            color = PANEL_RED_TEXT if move.side == RED else TEXT
            surface = self.body_font.render(move.text, True, color)
            if x > PANEL_LEFT and x + surface.get_width() > right_limit:
                x = PANEL_LEFT
                y += 29
            self.screen.blit(surface, (x, y))
            x += surface.get_width() + 15

    def _draw_label(self, label: str, value: str, top: int) -> None:
        label_surface = self.small_font.render(label, True, MUTED)
        value_surface = self.body_font.render(value, True, TEXT)
        self.screen.blit(label_surface, (PANEL_LEFT, top))
        self.screen.blit(value_surface, (PANEL_LEFT, top + 20))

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
        pygame.draw.rect(
            self.screen,
            fill,
            rect,
            border_radius=8,
        )
        pygame.draw.rect(
            self.screen,
            border,
            rect,
            2,
            border_radius=8,
        )
        surface = self.small_font.render(text, True, foreground)
        self.screen.blit(surface, surface.get_rect(center=rect.center))

    def _draw_depth_control(self) -> None:
        label = self.small_font.render("深度", True, MUTED)
        self.screen.blit(label, self.depth_label_pos)
        self._draw_button(self.depth_minus_button, "−")
        pygame.draw.rect(
            self.screen,
            PANEL_ELEVATED,
            self.depth_value_box,
            border_radius=8,
        )
        pygame.draw.rect(
            self.screen,
            PANEL_BORDER,
            self.depth_value_box,
            1,
            border_radius=8,
        )
        value = self.body_font.render(str(self.search_depth), True, TEXT)
        self.screen.blit(
            value,
            value.get_rect(center=self.depth_value_box.center),
        )
        self._draw_button(self.depth_plus_button, "+")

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
            self.engine.close()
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
    args = parser.parse_args(argv)
    try:
        ChessApp(
            show_window=not args.headless,
            sound_style=args.sound,
        ).run()
    except Exception as exc:
        print("gui error: {}".format(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
