from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from chinese_chess.search import mate_distance

from .drawing import Drawing, ScaledFont

SCORE_RED_TEXT = (159, 48, 47)
SCORE_BLACK_TEXT = (37, 38, 42)
SCORE_ZERO_TEXT = (92, 88, 82)


@dataclass(frozen=True)
class ScoreDisplay:
    """Shared score typography, colors and formatting for play and study panels."""

    number_font: ScaledFont
    mate_font: ScaledFont
    red_text: Tuple[int, int, int] = SCORE_RED_TEXT
    black_text: Tuple[int, int, int] = SCORE_BLACK_TEXT
    zero_text: Tuple[int, int, int] = SCORE_ZERO_TEXT

    @classmethod
    def from_drawing(cls, drawing: Drawing) -> "ScoreDisplay":
        return cls(
            number_font=drawing.tabular_font(18),
            mate_font=drawing.font(18, bold=True),
        )

    def presentation(
        self,
        score: Optional[int],
        *,
        mate_labels: Tuple[str, str] = ("胜", "负"),
        mate_join: str = " · ",
    ) -> Optional[Tuple[str, Tuple[int, int, int], ScaledFont]]:
        if score is None:
            return None
        plies = mate_distance(score)
        if plies is not None:
            label = mate_labels[0] if score > 0 else mate_labels[1]
            color = self.red_text if score > 0 else self.black_text
            return (
                "{}{}{}着".format(label, mate_join, plies),
                color,
                self.mate_font,
            )
        if score > 0:
            return "+{}".format(score), self.red_text, self.number_font
        if score < 0:
            return str(score), self.black_text, self.number_font
        return "0", self.zero_text, self.number_font
