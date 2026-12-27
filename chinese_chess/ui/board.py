from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import pygame

from chinese_chess.core.layout import (
    BLACK,
    BOARD_HEIGHT,
    BOARD_WIDTH,
    PIECES_PER_SIDE,
    RED,
    iter_bits,
)
from chinese_chess.paths import BRUSH_FONT_PATH
from chinese_chess.core.position import Move, Position
from .drawing import Drawing, ScaledFont

CELL_SIZE = 64
BOARD_LEFT = 48
BOARD_TOP = 96
BOARD_RIGHT = BOARD_LEFT + (BOARD_WIDTH - 1) * CELL_SIZE
BOARD_BOTTOM = BOARD_TOP + (BOARD_HEIGHT - 1) * CELL_SIZE
BOARD_FRAME_MARGIN = 48
BOARD_SURFACE_WIDTH = BOARD_RIGHT - BOARD_LEFT + BOARD_FRAME_MARGIN * 2
BOARD_SURFACE_HEIGHT = 768
FILE_LABEL_FONT_SIZE = 24
STAR_MARK_GAP = 5
STAR_MARK_ARM = 12
STAR_MARK_WIDTH = 2
STAR_MARK_SQUARES = (
    (2, 1),
    (2, 7),
    (7, 1),
    (7, 7),
    *((row, col) for row in (3, 6) for col in (0, 2, 4, 6, 8)),
)
PIECE_RADIUS = 28
PIECE_SUPERSAMPLE = 4
PIECE_OUTER_LINE_WIDTH = max(4, round(3.2 * PIECE_SUPERSAMPLE))
PIECE_INNER_LINE_WIDTH = max(2, round(1.4 * PIECE_SUPERSAMPLE))
PIECE_SPRITE_PADDING = 4
SELECTED_PIECE_SPRITE_PADDING = 12
PIECE_FONT_SIZE = 32
SELECTED_PIECE_SCALE = 1.2
SELECTED_PIECE_FONT_SIZE = round(PIECE_FONT_SIZE * SELECTED_PIECE_SCALE)
SELECTED_PIECE_LIFT = 8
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
RED_PIECE_TEXT = ("帅", "仕", "相", "马", "车", "炮", "兵")
BLACK_PIECE_TEXT = ("将", "士", "象", "马", "车", "炮", "卒")
WOOD = (226, 197, 139)
WOOD_DARK = (105, 73, 43)
RED_COLOR = (184, 45, 43)
BLACK_COLOR = (37, 38, 42)
HINT_GREEN = (76, 133, 89)
HINT_RED = (206, 40, 44)
HINT_DOT_RADIUS = 6
HINT_DOT_ALPHA = 204
HALO_WHITE = (255, 248, 232)


class _CalloutStyle(NamedTuple):
    size: int
    fill: Tuple[int, int, int]
    outline: Tuple[int, int, int]
    shadow: Tuple[int, int, int]
    duration_ms: Optional[int]
    start_scale: float
    drop_px: int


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


class _QueuedReplay(NamedTuple):
    steps: Tuple[_MoveStep, ...]
    base_position: Position
    forward: bool
    game_over: bool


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


@dataclass(frozen=True)
class BoardPicture:
    position: Position
    selected: Optional[Tuple[int, int]]
    selected_targets: Sequence[Move]
    last_move: Optional[Move]
    flipped: bool


class BoardView:
    """Owns board-local coordinates, drawing resources and transient effects."""

    def __init__(self, drawing: Drawing) -> None:
        self.drawing = drawing
        self.ui_scale = drawing.scale
        self.board_callout: Optional[_BoardCallout] = None
        self.capture_effects: List[_CaptureEffect] = []
        self.landing_effects: List[_LandingEffect] = []
        self.scheduled_sounds: List[_ScheduledSound] = []
        self.replay_motion: Optional[_ReplayMotion] = None
        self._queued_replays: List[_QueuedReplay] = []
        self.attention_marks: Dict[int, _AttentionMark] = {}
        self.picture: Optional[BoardPicture] = None
        self.update_drawing(drawing)

    def update_drawing(self, drawing: Drawing) -> None:
        self.drawing = drawing
        self.ui_scale = drawing.scale
        self.river_font = drawing.font_from_path(BRUSH_FONT_PATH, 40)
        self.file_label_font = drawing.font(FILE_LABEL_FONT_SIZE, bold=True)
        self.piece_highres_font = drawing.font(
            PIECE_FONT_SIZE * PIECE_SUPERSAMPLE,
            bold=True,
        )
        self.selected_piece_highres_font = drawing.font(
            SELECTED_PIECE_FONT_SIZE * PIECE_SUPERSAMPLE,
            bold=True,
        )
        self.callout_surfaces = self._build_callout_surfaces()
        self.piece_sprites = self._build_piece_sprites()
        self.attention_marker = self._build_attention_marker()
        self.surface = self._new_surface(
            (BOARD_SURFACE_WIDTH, BOARD_SURFACE_HEIGHT)
        )
        self.effect_layer = self._new_surface(self.surface.get_size(), pygame.SRCALPHA)

    def present(self, picture: BoardPicture) -> None:
        self.picture = picture

    @property
    def screen(self) -> pygame.Surface:
        return self.surface

    @property
    def has_queued_motion(self) -> bool:
        return bool(self._queued_replays)

    @property
    def position(self) -> Position:
        assert self.picture is not None
        return self.picture.position

    @property
    def selected(self) -> Optional[Tuple[int, int]]:
        assert self.picture is not None
        return self.picture.selected

    @property
    def selected_targets(self) -> Sequence[Move]:
        assert self.picture is not None
        return self.picture.selected_targets

    @property
    def last_move(self) -> Optional[Move]:
        assert self.picture is not None
        return self.picture.last_move

    @property
    def board_flipped(self) -> bool:
        assert self.picture is not None
        return self.picture.flipped

    def _px(self, value: float) -> int:
        return self.drawing.px(value)

    def _point_px(self, point: Sequence[float]) -> Tuple[int, int]:
        return self.drawing.point_px(point)

    def _size_px(self, size: Sequence[float]) -> Tuple[int, int]:
        return self.drawing.size_px(size)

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

    def _draw_polygon(self, surface: pygame.Surface, color: object, points: Sequence[Sequence[float]]) -> None:
        self.drawing.polygon(surface, color, points)

    def _draw_ellipse(self, surface: pygame.Surface, color: object, rect: object, width: int = 0) -> None:
        self.drawing.ellipse(surface, color, rect, width)

    def center(self, row: int, col: int, flipped: Optional[bool] = None) -> Tuple[int, int]:
        use_flipped = self.board_flipped if flipped is None else flipped
        display_row = row if use_flipped else BOARD_HEIGHT - 1 - row
        display_col = BOARD_WIDTH - 1 - col if use_flipped else col
        return BOARD_LEFT + display_col * CELL_SIZE, BOARD_TOP + display_row * CELL_SIZE

    def square_at(self, x: int, y: int, flipped: Optional[bool] = None) -> Optional[Tuple[int, int]]:
        use_flipped = self.board_flipped if flipped is None else flipped
        col = round((x - BOARD_LEFT) / CELL_SIZE)
        screen_row = round((y - BOARD_TOP) / CELL_SIZE)
        if not (0 <= col < BOARD_WIDTH and 0 <= screen_row < BOARD_HEIGHT):
            return None
        if abs(x - (BOARD_LEFT + col * CELL_SIZE)) > CELL_SIZE * 0.42:
            return None
        if abs(y - (BOARD_TOP + screen_row * CELL_SIZE)) > CELL_SIZE * 0.42:
            return None
        if use_flipped:
            return screen_row, BOARD_WIDTH - 1 - col
        return BOARD_HEIGHT - 1 - screen_row, col

    def _show_board_callout(
        self,
        text: str,
        started_ms: int,
    ) -> None:
        self.board_callout = _BoardCallout(
            text,
            started_ms,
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
        started_ms: int,
        game_over: bool,
    ) -> None:
        self._clear_capture_effects()
        self._clear_landing_effects()
        self._clear_scheduled_sounds()
        if not steps:
            self._clear_replay_motion()
            return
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
                    and game_over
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
        now_ms: int,
    ) -> None:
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

    def _refresh_replay_motion(self, now_ms: int) -> None:
        motion = self.replay_motion
        if (
            motion is not None
            and now_ms - motion.started_ms >= motion.movement_ms
        ):
            self._clear_replay_motion()

    def take_due_sounds(self, now_ms: int) -> Tuple[str, ...]:
        due: List[_ScheduledSound] = []
        remaining: List[_ScheduledSound] = []
        for scheduled in self.scheduled_sounds:
            if scheduled.play_at_ms <= now_ms:
                due.append(scheduled)
            else:
                remaining.append(scheduled)
        self.scheduled_sounds = remaining
        return tuple(item.kind for item in sorted(due, key=lambda item: item.play_at_ms))

    def show_callout(self, text: str, started_ms: int) -> None:
        self._show_board_callout(text, started_ms)

    def clear_callout(self) -> None:
        self._clear_board_callout()

    def schedule_sound(self, kind: str, play_at_ms: int) -> None:
        self._schedule_sound(kind, play_at_ms)

    def clear_motion(self) -> None:
        self._queued_replays.clear()
        self._clear_replay_motion()
        self._clear_capture_effects()
        self._clear_landing_effects()

    def clear_replay_motion(self) -> None:
        self._queued_replays.clear()
        self._clear_replay_motion()

    def clear_attention(self) -> None:
        self._clear_attention_marks()

    def replay(
        self,
        steps: Sequence[_MoveStep],
        base_position: Position,
        forward: bool,
        started_ms: int,
        game_over: bool,
    ) -> None:
        self._queued_replays.clear()
        self._start_replay_motion(
            steps,
            base_position,
            forward,
            started_ms,
            game_over,
        )

    def enqueue_replay(
        self,
        steps: Sequence[_MoveStep],
        base_position: Position,
        forward: bool,
        started_ms: int,
        game_over: bool = False,
    ) -> None:
        self._queued_replays.append(
            _QueuedReplay(
                tuple(steps),
                base_position,
                forward,
                game_over,
            )
        )
        self._start_next_queued_replay(started_ms)

    def enqueue_move(
        self,
        move: Move,
        base_position: Position,
        forward: bool,
        started_ms: int,
    ) -> None:
        self.enqueue_replay(
            (_MoveStep(move, None),),
            base_position,
            forward,
            started_ms,
        )

    def _start_next_queued_replay(self, now_ms: int) -> None:
        if self.replay_motion is not None or not self._queued_replays:
            return
        queued = self._queued_replays.pop(0)
        self._start_replay_motion(
            queued.steps,
            queued.base_position,
            queued.forward,
            now_ms,
            queued.game_over,
        )

    def append_live_move(
        self,
        move: Move,
        captured_piece: Optional[int],
        before_position: Position,
        now_ms: int,
    ) -> None:
        self._queued_replays.clear()
        self._enqueue_live_move(
            move,
            captured_piece,
            before_position,
            now_ms,
        )

    def latest_move_arrival_ms(self, now_ms: int) -> int:
        motion = self.replay_motion
        if motion is None:
            return now_ms
        return motion.started_ms + motion.movement_ms

    def reset(self) -> None:
        self._queued_replays.clear()
        self.clear_callout()
        self.clear_motion()
        self.clear_attention()
        self._clear_scheduled_sounds()

    def _board_center(self, row: int, col: int) -> Tuple[int, int]:
        return self.center(row, col)

    def _draw_board(self, now_ms: int) -> None:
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
        self._draw_star_marks()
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
            spacing = 16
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

        self._draw_file_labels()
        animation_ms = now_ms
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
        self._draw_board_callout(animation_ms)

    def _draw_star_marks(self) -> None:
        gap = STAR_MARK_GAP
        reach = gap + STAR_MARK_ARM
        for row, col in STAR_MARK_SQUARES:
            cx, cy = self._board_center(row, col)
            for dx in (-1, 1):
                outer_x = cx + dx * reach
                if outer_x < BOARD_LEFT or outer_x > BOARD_RIGHT:
                    continue
                for dy in (-1, 1):
                    corner_x = cx + dx * gap
                    corner_y = cy + dy * gap
                    self._draw_line(
                        self.screen,
                        WOOD_DARK,
                        (outer_x, corner_y),
                        (corner_x, corner_y),
                        STAR_MARK_WIDTH,
                    )
                    self._draw_line(
                        self.screen,
                        WOOD_DARK,
                        (corner_x, corner_y),
                        (corner_x, cy + dy * reach),
                        STAR_MARK_WIDTH,
                    )

    def _draw_file_labels(self) -> None:
        red_labels = ("九", "八", "七", "六", "五", "四", "三", "二", "一")
        black_labels = tuple(str(number) for number in range(1, 10))
        if self.board_flipped:
            top_labels, top_color = red_labels[::-1], RED_COLOR
            bottom_labels, bottom_color = black_labels[::-1], BLACK_COLOR
        else:
            top_labels, top_color = black_labels, BLACK_COLOR
            bottom_labels, bottom_color = red_labels, RED_COLOR
        top_y = BOARD_TOP - 56
        bottom_y = BOARD_BOTTOM + 56
        for col, (top_text, bottom_text) in enumerate(
            zip(top_labels, bottom_labels)
        ):
            x = BOARD_LEFT + col * CELL_SIZE
            for text, color, y in (
                (top_text, top_color, top_y),
                (bottom_text, bottom_color, bottom_y),
            ):
                self._blit_centered(
                    self.screen,
                    self.file_label_font.render(text, True, color),
                    (x, y),
                )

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
            font = self.drawing.font_from_path(BRUSH_FONT_PATH, style.size)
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
        now_ms: int,
    ) -> None:
        callout = self.board_callout
        if callout is None:
            return
        now = now_ms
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
                    (center[0], center[1] - SELECTED_PIECE_LIFT),
                    color,
                    piece_type,
                    selected=True,
                )

    def _make_piece_sprite(
        self,
        label: str,
        piece_color: Tuple[int, int, int],
        scale: float,
        *,
        highres_font: ScaledFont,
        elevated: bool,
    ) -> pygame.Surface:
        display_radius = round(PIECE_RADIUS * scale)
        padding = (
            SELECTED_PIECE_SPRITE_PADDING
            if elevated
            else PIECE_SPRITE_PADDING
        )
        display_size = (display_radius + padding) * 2
        render_size = display_size * PIECE_SUPERSAMPLE
        render_radius = display_radius * PIECE_SUPERSAMPLE
        center = render_size // 2
        surface = self._new_surface(
            (render_size, render_size),
            pygame.SRCALPHA,
        )

        shadow_x = round(3 * PIECE_SUPERSAMPLE * scale)
        shadow_y = round(5 * PIECE_SUPERSAMPLE * scale)
        if elevated:
            soft_radius = render_radius + round(
                1.25 * PIECE_SUPERSAMPLE * scale
            )
            soft_x = round(4 * PIECE_SUPERSAMPLE * scale)
            soft_y = round(7 * PIECE_SUPERSAMPLE * scale)
            self._draw_circle(
                surface,
                (69, 44, 24, 48),
                (center + soft_x, center + soft_y),
                soft_radius,
            )
        self._draw_circle(
            surface,
            (69, 44, 24, 105),
            (center + shadow_x, center + shadow_y),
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
            max(4, round(PIECE_OUTER_LINE_WIDTH * scale)),
        )
        self._draw_circle(
            surface,
            (205, 174, 119),
            (center, center),
            round(render_radius * 0.88),
            max(2, round(PIECE_INNER_LINE_WIDTH * scale)),
        )
        text = highres_font.render(label, True, piece_color)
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
                    highres_font=self.piece_highres_font,
                    elevated=False,
                )
                sprites[(color, piece_type, True)] = self._make_piece_sprite(
                    label,
                    piece_color,
                    SELECTED_PIECE_SCALE,
                    highres_font=self.selected_piece_highres_font,
                    elevated=True,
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

    def draw(self, now_ms: int) -> Tuple[str, ...]:
        assert self.picture is not None
        self.surface.fill(WOOD)
        self._draw_board(now_ms)
        sounds = self.take_due_sounds(now_ms)
        self._start_next_queued_replay(now_ms)
        return sounds
