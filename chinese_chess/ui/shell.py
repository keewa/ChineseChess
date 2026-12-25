from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import pygame

from .drawing import Drawing, dpi_scale, enable_dpi_awareness, window_dpi


class WindowShell:
    """Owns the window, display scale and frame lifecycle."""

    def __init__(
        self,
        logical_size: Tuple[int, int],
        icon_path: Path,
        show_window: bool,
        on_scale_changed: Callable[[Drawing], None],
        time_source: Optional[Callable[[], float]] = None,
        caption: str = "中国象棋",
    ) -> None:
        enable_dpi_awareness()
        pygame.init()
        if icon_path.exists():
            pygame.display.set_icon(pygame.image.load(str(icon_path)))
        pygame.display.set_caption(caption)
        self.logical_size = logical_size
        self.flags = 0 if show_window else pygame.HIDDEN
        self._show_window = show_window
        self._on_scale_changed = on_scale_changed
        scale = dpi_scale(window_dpi()) if show_window else 1.0
        self.drawing = Drawing(scale)
        self.screen = pygame.display.set_mode(
            self.drawing.size_px(logical_size),
            self.flags,
        )
        self.clock = pygame.time.Clock()
        self._time_source = time_source or time.perf_counter
        self._sampled_time: Optional[float] = None
        self.running = True
        self._window_handle = 0
        try:
            self._window_handle = int(
                pygame.display.get_wm_info().get("window", 0)
            )
        except (AttributeError, pygame.error):
            pass

    @property
    def ui_scale(self) -> float:
        return self.drawing.scale

    def close(self) -> None:
        self.running = False

    def current_time(self) -> float:
        if self._sampled_time is not None:
            return self._sampled_time
        return self._time_source()

    def refresh_scale(self) -> None:
        if not self._show_window or sys.platform != "win32":
            return
        scale = dpi_scale(window_dpi(self._window_handle))
        if abs(scale - self.drawing.scale) < 0.001:
            return
        drawing = Drawing(scale)
        self.screen = pygame.display.set_mode(
            drawing.size_px(self.logical_size),
            self.flags,
        )
        self.drawing = drawing
        self._on_scale_changed(drawing)

    def run(
        self,
        handle_event: Callable[[pygame.event.Event], None],
        frame: Callable[[], None],
    ) -> None:
        while self.running:
            self._sampled_time = self._time_source()
            try:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.running = False
                        continue
                    if event.type in (
                        pygame.WINDOWDISPLAYCHANGED,
                        pygame.WINDOWMOVED,
                    ):
                        self.refresh_scale()
                    handle_event(event)
                if not self.running:
                    break
                frame()
                pygame.display.flip()
                self.clock.tick(60)
            finally:
                self._sampled_time = None
