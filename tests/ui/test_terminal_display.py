import os
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

from chinese_chess.core.position import Position, START_FEN
from chinese_chess.core.rules import NATURAL_LIMIT_PLIES, RuleHistory
from chinese_chess.search import (
    MATE_SCORE,
    RESOLUTION_STRATEGY,
    STRATEGY_WIN_SCORE,
)
from chinese_chess.search.terminal import (
    TERMINAL_CHECKMATE,
    TERMINAL_RULE_DRAW,
    TERMINAL_STALEMATE,
    TERMINAL_VIOLATION,
    classify_terminal,
)
from chinese_chess.ui.drawing import Drawing
from chinese_chess.ui.score_display import ScoreDisplay


def _replay(fen, coordinates):
    position = Position.from_fen(fen)
    history = RuleHistory(position)
    moves = []
    for coordinate in coordinates:
        move = next(
            move
            for move in position.legal_moves()
            if move.coordinate() == coordinate
        )
        captured = position.piece_at(move.to_square)
        position.push(move)
        history.record_move(position, move, captured)
        moves.append(move)
    return position, history, moves


class TerminalClassificationTests(unittest.TestCase):
    def test_checkmate_stalemate_and_violation_are_distinguished(self):
        fen = "3aka3/4a4/9/1N7/9/9/9/9/9/3K5 w - - 0 1"
        root = Position.from_fen(fen)
        history = RuleHistory(root)
        for coordinate, expected in (
            ("b6c8", TERMINAL_CHECKMATE),
            ("d0e0", TERMINAL_STALEMATE),
        ):
            with self.subTest(coordinate=coordinate):
                move = next(
                    move
                    for move in root.legal_moves()
                    if move.coordinate() == coordinate
                )
                self.assertEqual(
                    classify_terminal(
                        root,
                        history,
                        (move,),
                        MATE_SCORE - 1,
                    ),
                    expected,
                )

        rule_fen = "c2a1k3/2c1a2R1/b6P1/8p/9/9/9/9/4K4/9 w - - 0 1"
        moves = (
            "h8h9",
            "f9f8",
            "h9h8",
            "f8f9",
            "h8h9",
            "f9f8",
            "h9h8",
            "f8f9",
        )
        rule_root = Position.from_fen(rule_fen)
        rule_history = RuleHistory(rule_root)
        _, _, played = _replay(rule_fen, moves)
        self.assertEqual(
            classify_terminal(
                rule_root,
                rule_history,
                played,
                MATE_SCORE - len(played),
            ),
            TERMINAL_VIOLATION,
        )

    def test_plain_score_has_no_terminal_kind(self):
        root = Position.from_fen(
            "3aka3/4a4/9/1N7/9/9/9/9/9/3K5 w - - 0 1"
        )
        self.assertIsNone(
            classify_terminal(
                root,
                RuleHistory(root),
                tuple(root.legal_moves())[:1],
                50,
            )
        )

    def test_rule_draw_is_reported_only_when_draw_classification_is_requested(self):
        root = Position.from_fen(START_FEN)
        history = RuleHistory(root)
        history._capture_age = NATURAL_LIMIT_PLIES - 1
        move = next(
            move
            for move in root.legal_moves()
            if move.coordinate() == "h0g2"
        )
        self.assertIsNone(
            classify_terminal(
                root,
                history,
                (move,),
                0,
            )
        )
        self.assertEqual(
            classify_terminal(
                root,
                history,
                (move,),
                0,
                allow_rule_draw=True,
            ),
            TERMINAL_RULE_DRAW,
        )


class ScoreDisplayTerminalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.init()

    def test_terminal_labels_match_panel_styles(self):
        display = ScoreDisplay.from_drawing(Drawing(scale=1.0))
        score = MATE_SCORE - 3
        for terminal, label in (
            ("mate", "将死"),
            ("stalemate", "困毙"),
            ("violation", "违规"),
        ):
            with self.subTest(terminal=terminal):
                played = display.presentation(score, terminal=terminal)
                self.assertEqual(played[0], "胜 · {} · 3着".format(label))
                study = display.presentation(
                    score,
                    mate_labels=("红胜", "黑胜"),
                    mate_join="·",
                    terminal=terminal,
                    show_outcome=True,
                    compact_plies=True,
                )
                self.assertEqual(study[0], "红胜·{}3着".format(label))
                self.assertEqual(study[1], display.red_text)
                study_lost = display.presentation(
                    -score,
                    mate_labels=("红胜", "黑胜"),
                    mate_join="·",
                    terminal=terminal,
                    show_outcome=True,
                    compact_plies=True,
                )
                self.assertEqual(study_lost[0], "黑胜·{}3着".format(label))
                self.assertEqual(study_lost[1], display.black_text)

    def test_strategy_results_use_outcome_labels_instead_of_raw_scores(self):
        display = ScoreDisplay.from_drawing(Drawing(scale=1.0))
        cases = (
            (STRATEGY_WIN_SCORE, "胜", "红胜"),
            (-STRATEGY_WIN_SCORE, "负", "黑胜"),
            (0, "和棋", "和棋"),
        )
        for score, play_label, study_label in cases:
            with self.subTest(score=score):
                play = display.presentation(
                    score,
                    resolution=RESOLUTION_STRATEGY,
                )
                self.assertEqual(play[0], play_label)
                study = display.presentation(
                    score,
                    mate_labels=("红胜", "黑胜"),
                    resolution=RESOLUTION_STRATEGY,
                )
                self.assertEqual(study[0], study_label)

        rule_draw = display.presentation(
            0,
            terminal=TERMINAL_RULE_DRAW,
        )
        self.assertEqual(rule_draw[0], "和棋")


if __name__ == "__main__":
    unittest.main()
