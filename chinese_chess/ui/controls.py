from __future__ import annotations

import pygame

from .drawing import Drawing, ScaledFont


BUTTON_FILL = (178, 174, 166)
BUTTON_BORDER = (139, 135, 128)
BUTTON_DISABLED_FILL = (201, 196, 188)
BUTTON_DISABLED_BORDER = (181, 176, 168)
BUTTON_DISABLED_TEXT = (139, 135, 128)
BUTTON_SELECTED_FILL = (76, 133, 89)
BUTTON_SELECTED_BORDER = (52, 96, 61)
VALUE_FILL = (232, 226, 215)
VALUE_BORDER = (179, 173, 164)
BUTTON_TEXT = (37, 38, 42)


def draw_button(
    drawing: Drawing,
    surface: pygame.Surface,
    rect: pygame.Rect,
    text: str,
    font: ScaledFont,
    *,
    enabled: bool = True,
    selected: bool = False,
) -> None:
    if selected:
        fill = BUTTON_SELECTED_FILL
        border = BUTTON_SELECTED_BORDER
        foreground = (255, 255, 255)
    else:
        fill = BUTTON_FILL if enabled else BUTTON_DISABLED_FILL
        border = BUTTON_BORDER if enabled else BUTTON_DISABLED_BORDER
        foreground = BUTTON_TEXT if enabled else BUTTON_DISABLED_TEXT
    drawing.rect(surface, fill, rect, border_radius=8)
    drawing.rect(surface, border, rect, 2, border_radius=8)
    label = font.render(text, True, foreground)
    drawing.blit_centered(surface, label, rect.center)


def draw_value_box(
    drawing: Drawing,
    surface: pygame.Surface,
    rect: pygame.Rect,
    value: str,
    font: ScaledFont,
    *,
    enabled: bool = True,
) -> int:
    drawing.rect(surface, VALUE_FILL, rect, border_radius=8)
    drawing.rect(surface, VALUE_BORDER, rect, 1, border_radius=8)
    text = font.render(
        value,
        True,
        BUTTON_TEXT if enabled else BUTTON_DISABLED_TEXT,
    )
    ink = text.get_bounding_rect()
    position = (
        rect.centerx - ink.centerx,
        rect.centery - ink.centery,
    )
    drawing.blit(surface, text, position)
    return position[1] + ink.bottom - 1
