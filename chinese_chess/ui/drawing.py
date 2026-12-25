from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

import pygame


class ScaledSurface:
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


class ScaledFont:
    __slots__ = ("native", "scale")

    def __init__(self, native: pygame.font.Font, scale: float) -> None:
        self.native = native
        self.scale = scale

    def render(
        self,
        text: str,
        antialias: bool,
        color: Tuple[int, int, int],
    ) -> ScaledSurface:
        return ScaledSurface(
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


def enable_dpi_awareness() -> None:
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


def window_dpi(window_handle: Optional[int] = None) -> int:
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


def dpi_scale(dpi: int) -> float:
    if dpi < 48 or dpi > 960:
        return 1.0
    return max(0.75, dpi / 96.0)


class Drawing:
    """Pygame drawing in logical units at one display scale."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

    def font(self, size: int, bold: bool = False) -> ScaledFont:
        pixel_size = self._font_size(size)
        for name in (
            "microsoftyahei",
            "simhei",
            "notosanscjksc",
            "wenquanyizenhei",
        ):
            path = pygame.font.match_font(name, bold=bold)
            if path:
                return ScaledFont(
                    pygame.font.Font(path, pixel_size),
                    self.scale,
                )
        return ScaledFont(
            pygame.font.SysFont(None, pixel_size, bold=bold),
            self.scale,
        )

    def font_from_path(self, path: Path, size: int) -> ScaledFont:
        return ScaledFont(
            pygame.font.Font(str(path), self._font_size(size)),
            self.scale,
        )

    def tabular_font(self, size: int) -> ScaledFont:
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
                return ScaledFont(
                    pygame.font.Font(path, self._font_size(size)),
                    self.scale,
                )
        return self.font(size)

    def px(self, value: float) -> int:
        return int(round(value * self.scale))

    def point_px(
        self,
        point: Sequence[float],
    ) -> Tuple[int, int]:
        return (self.px(point[0]), self.px(point[1]))

    def size_px(self, size: Sequence[float]) -> Tuple[int, int]:
        return (
            max(1, self.px(size[0])),
            max(1, self.px(size[1])),
        )

    def rect_px(self, rect: pygame.Rect) -> pygame.Rect:
        left = self.px(rect.left)
        top = self.px(rect.top)
        right = self.px(rect.right)
        bottom = self.px(rect.bottom)
        return pygame.Rect(
            left,
            top,
            max(0, right - left),
            max(0, bottom - top),
        )

    def point_logical(
        self,
        point: Sequence[float],
    ) -> Tuple[int, int]:
        return (
            int(round(point[0] / self.scale)),
            int(round(point[1] / self.scale)),
        )

    def new_surface(
        self,
        size: Sequence[float],
        flags: int = 0,
    ) -> pygame.Surface:
        return pygame.Surface(self.size_px(size), flags)

    @staticmethod
    def native_surface(source: object) -> pygame.Surface:
        native = getattr(source, "native", None)
        return native if isinstance(native, pygame.Surface) else source

    def blit(
        self,
        surface: pygame.Surface,
        source: object,
        destination: object,
    ) -> None:
        native = self.native_surface(source)
        if destination is None:
            position = (0, 0)
        elif isinstance(destination, pygame.Rect):
            position = destination.topleft
        else:
            position = destination
        surface.blit(native, self.point_px(position))

    def blit_centered(
        self,
        surface: pygame.Surface,
        source: object,
        center: Sequence[float],
    ) -> None:
        native = self.native_surface(source)
        center_x, center_y = self.point_px(center)
        surface.blit(
            native,
            (
                center_x - native.get_width() // 2,
                center_y - native.get_height() // 2,
            ),
        )

    def rect(
        self,
        surface: pygame.Surface,
        color: object,
        rect: object,
        width: int = 0,
        border_radius: int = 0,
    ) -> None:
        logical = rect if isinstance(rect, pygame.Rect) else pygame.Rect(rect)
        pygame.draw.rect(
            surface,
            color,
            self.rect_px(logical),
            max(1, self.px(width)) if width else 0,
            border_radius=max(0, self.px(border_radius)),
        )

    def line(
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
            self.point_px(start),
            self.point_px(end),
            max(1, self.px(width)),
        )

    def circle(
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
            self.point_px(center),
            max(1, self.px(radius)),
            max(1, self.px(width)) if width else 0,
        )

    def polygon(
        self,
        surface: pygame.Surface,
        color: object,
        points: Sequence[Sequence[float]],
    ) -> None:
        pygame.draw.polygon(
            surface,
            color,
            [self.point_px(point) for point in points],
        )

    def ellipse(
        self,
        surface: pygame.Surface,
        color: object,
        rect: object,
        width: int = 0,
    ) -> None:
        logical = rect if isinstance(rect, pygame.Rect) else pygame.Rect(rect)
        pygame.draw.ellipse(
            surface,
            color,
            self.rect_px(logical),
            max(1, self.px(width)) if width else 0,
        )

    def _font_size(self, size: int) -> int:
        return max(1, round(size * self.scale))
