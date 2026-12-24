import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

from chinese_chess.gui import (
    APP_ICON_PATH,
    DEBUG_PANEL_LEFT,
    DEBUG_PANEL_RIGHT,
    DEFAULT_SEARCH_DEPTH,
    INFO_DIVIDER_Y,
    INFO_HISTORY_TOP,
    MAX_SEARCH_DEPTH,
    MAX_TIME_LIMIT,
    MIN_SEARCH_DEPTH,
    MIN_TIME_LIMIT,
    PANEL_BORDER,
    PANEL_LEFT,
    PANEL_RIGHT,
    SCORE_BLACK_TEXT,
    SCORE_RED_TEXT,
    ChessApp,
    _screen_to_square,
    _square_center,
)
from chinese_chess.diagnostics import SearchTrace
from chinese_chess.layout import BLACK, BOARD_WIDTH, PIECES_PER_SIDE, RED
from chinese_chess.engine_client import EngineEvent
from chinese_chess.notation import ChineseMove
from chinese_chess.openings import load_single_opening, opening_position
from chinese_chess.play_book import PlayBook
from chinese_chess.position import Position, START_FEN
from chinese_chess.rules import (
    LONG_CHECK_LOSS,
    MUTUAL_CHECK_DRAW,
    NATURAL_LIMIT_DRAW,
    REPETITION_DRAW,
    RuleDecision,
    RuleHistory,
)
from chinese_chess.root_perturbation import (
    RootPerturbationConfig,
    RootPerturbationEvent,
)


REAL_OPENING_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "openings"
    / "wxf_real"
    / "wxf_real_001.json"
)


class FakeEngine:
    def __init__(self):
        self.searching = False
        self.started = []
        self.cancelled = 0
        self.stopped = 0
        self.events = []
        self.search_calls = 0
        self.evaluators = []
        self.evaluator = None
        self.mate_policies = []
        self.candidate_requests = []
        self.defer_variation = False

    def start_search(
        self,
        moves,
        depth=3,
        time_limit=None,
        mate_policy="shortest",
    ):
        self.search_calls += 1
        self.searching = True
        self.mate_policies.append(mate_policy)
        self.started.append((tuple(moves), depth, time_limit))
        return self.search_calls

    def cancel_search(self):
        self.cancelled += 1
        self.searching = False

    def stop_search(self):
        self.stopped += 1
        self.searching = False

    def set_evaluator(self, nnue_model):
        self.evaluator = nnue_model
        self.evaluators.append(nnue_model)
        self.searching = False

    def request_root_candidates(
        self,
        seed,
        margin,
        candidate_limit,
        start_ply,
        end_ply,
        opening_scatter,
    ):
        self.candidate_requests.append(
            (
                seed,
                margin,
                candidate_limit,
                start_ply,
                end_ply,
                opening_scatter,
            )
        )
        if not self.defer_variation:
            raise RuntimeError("test engine does not defer variation")

    def poll_events(self):
        events = self.events
        self.events = []
        return events

    def close(self):
        pass


def _board_region_bytes(app, row, col, radius=40):
    center_x, center_y = _square_center(row, col)
    rect = pygame.Rect(
        center_x - radius,
        center_y - radius,
        radius * 2,
        radius * 2,
    )
    return pygame.image.tobytes(
        app.screen.subsurface(rect),
        "RGB",
    )


class GuiTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        book_path = Path(directory.name) / "unavailable-book.json"
        default_path = patch("chinese_chess.gui.DEFAULT_PLAY_BOOK_PATH", book_path)
        default_path.start()
        self.addCleanup(default_path.stop)

    def test_app_icon_asset_is_available(self):
        self.assertTrue(APP_ICON_PATH.exists())
        self.assertTrue((APP_ICON_PATH.parent / "app-icon.ico").exists())

    def test_brush_callout_font_is_bundled_with_its_license(self):
        font_root = Path(__file__).resolve().parent.parent / "assets" / "fonts"
        font_files = [
            path
            for path in font_root.rglob("*")
            if path.is_file() and path.suffix.lower() in {".ttf", ".otf"}
        ]
        self.assertTrue(font_files)
        for font_path in font_files:
            accompanying_texts = [
                path
                for path in font_path.parent.iterdir()
                if (
                    path.is_file()
                    and path != font_path
                    and path.suffix.lower() in {".txt", ".md"}
                )
            ]
            self.assertTrue(accompanying_texts)
            self.assertTrue(
                all(path.stat().st_size > 0 for path in accompanying_texts)
            )

    def test_check_move_produces_a_board_callout(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.position = Position.from_fen(
                "4k4/9/9/9/9/9/9/9/9/R2K5 w - - 0 1"
            )
            app.rule_history = RuleHistory(app.position)
            app.legal_moves = app.position.legal_moves()
            app.handle_square_click(0, 0)
            app.handle_square_click(9, 0)

            self.assertFalse(app.game_over)
            self.assertIsNotNone(app.board_callout)
            self.assertTrue(app.board_callout.text.strip())
            app.draw()
        finally:
            app.engine.close()

    def test_check_feedback_changes_king_visually_and_clears(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            checked_fen = (
                "rnbakabnr/9/7c1/p1p1p1p1p/9/9/"
                "P1P1P1P1P/1C5C1/4A4/RcB1KABNR w - - 0 2"
            )
            app.position = Position.from_fen(checked_fen)
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=1000,
            ):
                app.draw()
            marked = _board_region_bytes(app, 0, 4)

            app.position = Position.from_fen(
                checked_fen.replace(" w ", " b ")
            )
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=1100,
            ):
                app.draw()
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=24 * 60 * 60 * 1000,
            ):
                app.draw()
            cleared = _board_region_bytes(app, 0, 4)
            self.assertNotEqual(marked, cleared)
        finally:
            app.engine.close()

    def test_mate_callout_remains_until_leaving_the_terminal_position(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.position = Position.from_fen(
                "4k4/1R7/9/9/9/9/9/9/9/R2K5 w - - 0 1"
            )
            app.rule_history = RuleHistory(app.position)
            app.legal_moves = app.position.legal_moves()
            app.handle_square_click(0, 0)
            app.handle_square_click(9, 0)

            self.assertTrue(app.game_over)
            self.assertIsNotNone(app.board_callout)
            self.assertTrue(app.board_callout.text.strip())
            later_ms = app.board_callout.started_ms + 24 * 60 * 60 * 1000
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=later_ms,
            ):
                app.draw()
            self.assertIsNotNone(app.board_callout)
            app.undo_move()
            self.assertIsNone(app.board_callout)

            app.position = Position.from_fen(
                "4k4/9/9/9/9/9/9/9/9/R2K5 w - - 0 1"
            )
            app.rule_history = RuleHistory(app.position)
            app.legal_moves = app.position.legal_moves()
            app.handle_square_click(0, 0)
            app.handle_square_click(9, 0)
            self.assertIsNotNone(app.board_callout)
            app.reset_game()
            self.assertIsNone(app.board_callout)
        finally:
            app.engine.close()

    def test_stalemate_without_check_still_ends_the_game(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.position = Position.from_fen(
                "4k4/9/6N2/9/9/9/9/9/4P4/3RKR3 b - - 0 1"
            )
            app.rule_history = RuleHistory(app.position)

            self.assertTrue(app._evaluate_after_move())

            self.assertTrue(app.game_over)
            self.assertFalse(app.position.is_in_check(app.position.side))
            self.assertIsNotNone(app.board_callout)
            later_ms = app.board_callout.started_ms + 24 * 60 * 60 * 1000
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=later_ms,
            ):
                app.draw()
            self.assertIsNotNone(app.board_callout)
            self.assertTrue(app.status.strip())
        finally:
            app.engine.close()

    def test_rule_endings_have_descriptions_and_persistent_terminal_callouts(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            decisions = (
                RuleDecision(LONG_CHECK_LOSS, RED),
                RuleDecision(LONG_CHECK_LOSS, BLACK),
                RuleDecision(MUTUAL_CHECK_DRAW, None),
                RuleDecision(NATURAL_LIMIT_DRAW, None),
                RuleDecision(REPETITION_DRAW, None),
            )
            for decision in decisions:
                app.game_over = True
                app.rule_decision = decision
                app._sync_terminal_callout()

                self.assertIsNotNone(app.board_callout)
                self.assertTrue(app.board_callout.text.strip())
                description = app._rule_status(decision)
                self.assertTrue(description.strip())
                self.assertNotEqual(description, decision.reason)
                later_ms = app.board_callout.started_ms + 24 * 60 * 60 * 1000
                with patch(
                    "chinese_chess.gui.pygame.time.get_ticks",
                    return_value=later_ms,
                ):
                    app.draw()
                self.assertIsNotNone(app.board_callout)
        finally:
            app.engine.close()

    def test_capture_triggers_nonblocking_feedback_and_tracks_move_order(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.side_is_computer[BLACK] = False
            capture_fen = "4k4/9/9/9/9/9/9/9/4r4/4R3K w - - 0 1"

            def prepare_capture():
                app.reset_game()
                app.position = Position.from_fen(capture_fen)
                app.rule_history = RuleHistory(app.position)
                app.legal_moves = app.position.legal_moves()

            prepare_capture()
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=1000,
            ):
                app.handle_square_click(0, 4)
                app.handle_square_click(1, 4)

                self.assertIsNotNone(app.replay_motion)
                self.assertTrue(app.capture_effects)
                self.assertEqual(app.history, ["e0e1"])
                app.draw()
                self.assertEqual(app.history, ["e0e1"])

                app.handle_square_click(9, 4)
                app.handle_square_click(9, 3)
                self.assertEqual(app.history, ["e0e1", "e9d9"])
                self.assertEqual(len(app.replay_motion.steps), 2)
                self.assertTrue(app.capture_effects)

            prepare_capture()
            app.handle_square_click(0, 4)
            app.handle_square_click(1, 4)
            self.assertIsNotNone(app.replay_motion)
            self.assertTrue(app.capture_effects)
            later_ms = app.replay_motion.started_ms + 24 * 60 * 60 * 1000
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=later_ms,
            ):
                app.draw()
            self.assertIsNone(app.replay_motion)
            self.assertEqual(app.capture_effects, [])

            prepare_capture()
            app.handle_square_click(0, 4)
            app.handle_square_click(1, 4)
            self.assertIsNotNone(app.replay_motion)
            app.reset_game()
            self.assertIsNone(app.replay_motion)
            self.assertEqual(app.capture_effects, [])
        finally:
            app.engine.close()

    def test_engine_capture_uses_the_same_feedback_path(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.position = Position.from_fen(
                "4k4/9/9/9/9/9/9/9/4r4/4R3K w - - 0 1"
            )
            app.rule_history = RuleHistory(app.position)
            app.legal_moves = app.position.legal_moves()
            app.awaiting_engine = True

            app._apply_engine_bestmove(
                EngineEvent("bestmove", "bestmove e0e1")
            )

            self.assertEqual(app.history, ["e0e1"])
            self.assertIsNotNone(app.replay_motion)
            self.assertTrue(app.capture_effects)
            app.draw()
        finally:
            app.engine.close()

    def test_capture_target_feedback_is_visible_and_clears(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.position = Position.from_fen(
                "k8/9/9/9/4r4/9/9/9/9/4R3K w - - 0 1"
            )
            app.rule_history = RuleHistory(app.position)
            app.legal_moves = app.position.legal_moves()
            app.draw()
            baseline = _board_region_bytes(app, 5, 4)

            app.handle_square_click(0, 4)
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=1000,
            ):
                app.draw()
            marked = _board_region_bytes(app, 5, 4)
            self.assertNotEqual(marked, baseline)

            app.handle_square_click(9, 8)
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=1100,
            ):
                app.draw()
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=24 * 60 * 60 * 1000,
            ):
                app.draw()
            cleared = _board_region_bytes(app, 5, 4)
            self.assertEqual(cleared, baseline)
        finally:
            app.engine.close()

    def test_consecutive_live_moves_keep_their_chronological_order(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.side_is_computer[BLACK] = False
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=1000,
            ):
                app.handle_square_click(2, 7)
                app.handle_square_click(2, 4)
                app.handle_square_click(9, 7)
                app.handle_square_click(7, 6)

            self.assertEqual(app.history, ["h2e2", "h9g7"])
            self.assertIsNotNone(app.replay_motion)
            first, second = app.replay_motion.steps
            self.assertEqual(
                first.moving_piece // PIECES_PER_SIDE,
                RED,
            )
            self.assertEqual(
                second.moving_piece // PIECES_PER_SIDE,
                BLACK,
            )
            self.assertEqual(
                first.after_position.fen(),
                second.before_position.fen(),
            )
            app.draw()
        finally:
            app.engine.close()

    def test_flipped_board_keeps_mouse_and_logical_squares_aligned(self):
        for row, col in ((0, 0), (0, 8), (9, 0), (9, 8), (4, 3)):
            center = _square_center(row, col, flipped=True)
            self.assertEqual(
                _screen_to_square(*center, flipped=True),
                (row, col),
            )

    def test_all_piece_styles_are_pre_rendered(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            self.assertEqual(len(app.piece_sprites), 28)
        finally:
            app.engine.close()

    def test_red_pawn_can_be_selected_and_moved(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.handle_square_click(3, 4)
            self.assertEqual(app.selected, (3, 4))
            app.handle_square_click(4, 4)
            self.assertEqual(app.history, ["e3e4"])
            self.assertEqual(app.history_notation[0].text, "兵五进一")
            self.assertTrue(app.awaiting_engine)
            self.assertEqual(
                engine.started,
                [(("e3e4",), DEFAULT_SEARCH_DEPTH, None)],
            )
            self.assertEqual(engine.mate_policies, ["first"])
            app.draw()
        finally:
            app.engine.close()

    def test_opening_book_move_bypasses_engine_search(self):
        book = PlayBook.from_entries(
            {"h2e2": {"b9c7": 2}}
        )
        engine = FakeEngine()
        app = ChessApp(
            engine,
            show_window=False,
            opening_book=book,
        )
        try:
            app.handle_square_click(2, 7)
            app.handle_square_click(2, 4)

            self.assertEqual(app.history, ["h2e2", "b9c7"])
            self.assertEqual(engine.started, [])
            self.assertFalse(app.awaiting_engine)
        finally:
            app.engine.close()

    def test_disabling_opening_book_restores_engine_search(self):
        book = PlayBook.from_entries({"h2e2": {"b9c7": 1}})
        engine = FakeEngine()
        app = ChessApp(
            engine,
            show_window=False,
            opening_book=book,
        )
        try:
            app.handle_event(
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN,
                    button=1,
                    pos=app.opening_book_button.center,
                )
            )
            self.assertFalse(app.opening_book_enabled)
            app.handle_square_click(2, 7)
            app.handle_square_click(2, 4)

            self.assertEqual(app.history, ["h2e2"])
            self.assertEqual(len(engine.started), 1)
            self.assertTrue(app.awaiting_engine)
        finally:
            app.engine.close()

    def test_opening_book_miss_falls_back_to_search(self):
        book = PlayBook.from_entries({"h2e2": {"b9c7": 1}})
        engine = FakeEngine()
        app = ChessApp(
            engine,
            show_window=False,
            opening_book=book,
        )
        try:
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)

            self.assertEqual(app.history, ["e3e4"])
            self.assertEqual(len(engine.started), 1)
            self.assertTrue(app.awaiting_engine)
        finally:
            app.engine.close()

    def test_consecutive_book_moves_advance_until_search_is_needed(self):
        book = PlayBook.from_entries(
            {
                "": {"h2e2": 1},
                "h2e2": {"b9c7": 1},
                "h2e2 b9c7": {"h0g2": 1},
            }
        )
        engine = FakeEngine()
        app = ChessApp(
            engine,
            show_window=False,
            opening_book=book,
        )
        try:
            app.set_side_controller(RED, True)

            self.assertEqual(app.history, ["h2e2", "b9c7", "h0g2"])
            self.assertEqual(len(engine.started), 1)
            self.assertTrue(app.awaiting_engine)
            self.assertEqual(app.search_side, BLACK)
        finally:
            app.engine.close()

    def test_two_computers_continue_after_engine_event(self):
        engines = []

        def make_engine(*_args, **_kwargs):
            engine = FakeEngine()
            engines.append(engine)
            return engine

        book = PlayBook.from_entries({"": {"h2e2": 1}})
        with patch(
            "chinese_chess.gui.EngineClient",
            side_effect=make_engine,
        ):
            app = ChessApp(
                show_window=False,
                opening_book=book,
            )
            try:
                app.set_side_controller(RED, True)
                self.assertEqual(app.history, ["h2e2"])
                self.assertTrue(engines)

                engines[0].events.append(
                    EngineEvent("bestmove", "bestmove b9c7")
                )
                app.process_engine_events()

                self.assertEqual(app.history, ["h2e2", "b9c7"])
                self.assertTrue(app.awaiting_engine)
                self.assertTrue(
                    any(
                        engine.started
                        and engine.started[-1][0] == ("h2e2", "b9c7")
                        for engine in engines
                    )
                )
            finally:
                for engine in engines:
                    engine.close()

    def test_reset_restores_initial_position(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            app.reset_game()
            self.assertEqual(app.history, [])
            self.assertEqual(app.position.side_text, "w")
            self.assertFalse(app.awaiting_engine)
        finally:
            app.engine.close()

    def test_side_depths_are_independent_and_search_uses_each_depth(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.opening_book_enabled = False
            app.set_side_depth(RED, MAX_SEARCH_DEPTH - 1)
            app._adjust_side_depth(RED, 1)
            self.assertEqual(app.search_depths[RED], MAX_SEARCH_DEPTH)
            app.set_side_depth(BLACK, 3)
            self.assertEqual(app.search_depths[RED], MAX_SEARCH_DEPTH)
            self.assertEqual(app.search_depths[BLACK], 3)

            app.reset_game()
            self.assertEqual(app.search_depths[RED], MAX_SEARCH_DEPTH)
            self.assertEqual(app.search_depths[BLACK], 3)

            app.set_side_controller(RED, True)
            self.assertEqual(
                engine.started[-1],
                ((), MAX_SEARCH_DEPTH, None),
            )
            app._apply_engine_bestmove(
                EngineEvent(
                    "bestmove",
                    "bestmove e3e4",
                    engine.search_calls,
                )
            )
            self.assertEqual(
                engine.started[-1],
                (("e3e4",), 3, None),
            )
        finally:
            app.engine.close()

    def test_seat_panels_fit_independent_modes_and_depths(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            self.assertEqual(PANEL_RIGHT - PANEL_LEFT, 480)
            self.assertEqual(DEBUG_PANEL_RIGHT - DEBUG_PANEL_LEFT, 400)
            app.opening_book_enabled = False
            app.set_side_depth(RED, 4)
            app._select_seat_mode(RED, "baseline")
            app._select_seat_mode(BLACK, "human")

            self.assertTrue(app.side_is_computer[RED])
            self.assertEqual(app.side_evaluator[RED], "baseline")
            self.assertFalse(app.side_is_computer[BLACK])
            self.assertEqual(engine.started[-1][1], 4)
        finally:
            app.engine.close()

    def test_time_control_keeps_search_limit_within_supported_range(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            for depth in app.search_depths.values():
                self.assertGreaterEqual(depth, MIN_SEARCH_DEPTH)
                self.assertLessEqual(depth, MAX_SEARCH_DEPTH)
            self.assertGreaterEqual(app.time_limit, MIN_TIME_LIMIT)
            self.assertLessEqual(app.time_limit, MAX_TIME_LIMIT)

            app.handle_event(
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN,
                    button=1,
                    pos=app.time_plus_button.center,
                )
            )
            self.assertGreaterEqual(app.time_limit, MIN_TIME_LIMIT)
            self.assertLessEqual(app.time_limit, MAX_TIME_LIMIT)
            app.handle_event(
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN,
                    button=1,
                    pos=app.time_minus_button.center,
                )
            )
            self.assertGreaterEqual(app.time_limit, MIN_TIME_LIMIT)
            self.assertLessEqual(app.time_limit, MAX_TIME_LIMIT)

            app.set_side_depth(RED, 1)
            app.set_side_depth(BLACK, 1)
            app.time_limit = MIN_TIME_LIMIT
            app._adjust_side_depth(RED, -1)
            self.assertTrue(
                app.search_depths[RED] > MIN_SEARCH_DEPTH
                or app.time_limit > MIN_TIME_LIMIT
            )

            app.time_limit = MAX_TIME_LIMIT
            app.set_side_depth(RED, MIN_SEARCH_DEPTH)
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            self.assertTrue(engine.started)
            self.assertEqual(engine.started[-1][2], MAX_TIME_LIMIT)

            app.time_limit = MAX_TIME_LIMIT
            app.handle_event(
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN,
                    button=1,
                    pos=app.time_plus_button.center,
                )
            )
            self.assertLessEqual(app.time_limit, MAX_TIME_LIMIT)
        finally:
            app.engine.close()

    def test_side_clocks_accumulate_and_pause(self):
        clock = [100.0]
        engine = FakeEngine()
        with patch(
            "chinese_chess.gui.time.perf_counter",
            side_effect=lambda: clock[0],
        ):
            app = ChessApp(engine, show_window=False)
            try:
                app.opening_book_enabled = False
                clock[0] = 102.5
                self.assertEqual(app._current_side_time(RED), 0.0)
                clock[0] = 103.5
                app.handle_square_click(3, 4)
                clock[0] = 104.0
                app.handle_square_click(4, 4)
                engine.events = [
                    EngineEvent(
                        "bestmove",
                        "bestmove b7b0",
                        engine.search_calls,
                    )
                ]
                clock[0] = 105.0
                app.process_engine_events()
                clock[0] = 107.2

                self.assertEqual(
                    app._format_elapsed_time(
                        app._current_side_time(RED)
                    ),
                    "00:02",
                )
                self.assertEqual(
                    app._format_elapsed_time(
                        app._current_side_time(BLACK)
                    ),
                    "00:01",
                )

                app.toggle_pause()
                clock[0] = 110.0
                paused_red = app._current_side_time(RED)
                app.toggle_pause()
                clock[0] = 112.4
                self.assertEqual(
                    app._format_elapsed_time(paused_red),
                    "00:02",
                )
                self.assertEqual(
                    app._format_elapsed_time(
                        app._current_side_time(RED)
                    ),
                    "00:05",
                )
            finally:
                app.engine.close()

    def test_computer_clock_waits_for_search_and_skips_book(self):
        clock = [100.0]
        engine = FakeEngine()
        book = PlayBook.from_entries({"": {"c3c4": 1}})
        with patch(
            "chinese_chess.gui.time.perf_counter",
            side_effect=lambda: clock[0],
        ):
            app = ChessApp(
                engine,
                show_window=False,
                opening_book=book,
            )
            try:
                clock[0] = 112.0
                app.set_side_controller(RED, True)
                self.assertEqual(app.history, ["c3c4"])
                self.assertTrue(app.awaiting_engine)
                self.assertEqual(app._active_engine_side, BLACK)
                self.assertEqual(app._current_side_time(RED), 0.0)
                self.assertEqual(app._current_side_time(BLACK), 0.0)

                clock[0] = 115.0
                engine.events = [
                    EngineEvent(
                        "bestmove",
                        "bestmove b7c7",
                        engine.search_calls,
                    )
                ]
                app.process_engine_events()
                self.assertEqual(app._current_side_time(BLACK), 3.0)
                self.assertTrue(app.awaiting_engine)
                self.assertEqual(app._active_engine_side, RED)

                clock[0] = 117.25
                self.assertEqual(app._current_side_time(RED), 2.25)
            finally:
                app.engine.close()

    def test_undo_and_redo_restore_side_clocks(self):
        clock = [100.0]
        engine = FakeEngine()
        with patch(
            "chinese_chess.gui.time.perf_counter",
            side_effect=lambda: clock[0],
        ):
            app = ChessApp(engine, show_window=False)
            try:
                app.opening_book_enabled = False
                clock[0] = 102.0
                app.handle_square_click(3, 4)
                app.handle_square_click(4, 4)
                engine.events = [
                    EngineEvent(
                        "bestmove",
                        "bestmove b7b0",
                        engine.search_calls,
                    )
                ]
                clock[0] = 104.0
                app.process_engine_events()
                clock[0] = 106.0
                app.undo_move()
                self.assertEqual(app._current_side_time(RED), 0.0)
                self.assertEqual(app._current_side_time(BLACK), 0.0)

                clock[0] = 108.0
                app.redo_move()
                self.assertEqual(app._current_side_time(RED), 2.0)
                self.assertEqual(app._current_side_time(BLACK), 2.0)
            finally:
                app.engine.close()

    def test_undo_while_engine_is_thinking_removes_human_move(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            self.assertEqual(app.history, ["e3e4"])
            self.assertTrue(app.awaiting_engine)
            app.undo_move()
            self.assertEqual(app.history, [])
            self.assertEqual(app.position.fen(), START_FEN)
            self.assertFalse(app.awaiting_engine)
            self.assertGreaterEqual(engine.cancelled, 1)
        finally:
            app.engine.close()

    def test_undo_after_engine_reply_restores_previous_red_turn(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            app._apply_engine_bestmove(EngineEvent("bestmove", "bestmove b7b0"))
            self.assertEqual(app.history, ["e3e4", "b7b0"])
            self.assertEqual(app.position.side_text, "w")
            app.undo_move()
            self.assertEqual(app.history, [])
            self.assertEqual(app.position.fen(), START_FEN)
            self.assertFalse(app.awaiting_engine)
            self.assertFalse(app.paused)
        finally:
            app.engine.close()

    def test_round_undo_auto_pauses_when_computer_is_next(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.set_side_controller(RED, True)
            app._apply_engine_bestmove(
                EngineEvent(
                    "bestmove",
                    "bestmove e3e4",
                    engine.search_calls,
                )
            )
            app._apply_engine_bestmove(
                EngineEvent(
                    "bestmove",
                    "bestmove b7b0",
                    engine.search_calls,
                )
            )
            self.assertEqual(len(app.history), 2)
            self.assertFalse(app.paused)
            started = len(engine.started)

            app.undo_move()
            self.assertEqual(app.history, [])
            self.assertTrue(app.paused)
            self.assertEqual(len(engine.started), started)

            app.redo_move()
            self.assertEqual(app.history, ["e3e4", "b7b0"])
            self.assertTrue(app.paused)
            self.assertEqual(len(engine.started), started)

            app.toggle_pause()
            self.assertFalse(app.paused)
            self.assertEqual(app._active_engine_side, RED)
            self.assertEqual(len(engine.started), started + 1)
        finally:
            app.engine.close()

    def test_computer_move_after_undo_cancels_stale_redo(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.opening_book_enabled = False
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            engine.events = [
                EngineEvent(
                    "bestmove",
                    "bestmove b7b0",
                    engine.search_calls,
                )
            ]
            app.process_engine_events()
            self.assertEqual(app.history, ["e3e4", "b7b0"])

            app.undo_move()
            self.assertEqual(app.history, [])

            app.set_side_controller(BLACK, False)
            app.set_side_controller(RED, True)
            engine.events = [
                EngineEvent(
                    "bestmove",
                    "bestmove e3e4",
                    engine.search_calls,
                )
            ]
            app.process_engine_events()
            self.assertEqual(app.history, ["e3e4"])

            app.redo_move()
            self.assertEqual(app.history, ["e3e4"])
        finally:
            app.engine.close()

    def test_unfinished_round_undo_removes_only_its_red_move(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.set_side_controller(RED, True)
            app._apply_engine_bestmove(
                EngineEvent(
                    "bestmove",
                    "bestmove e3e4",
                    engine.search_calls,
                )
            )
            self.assertEqual(app.history, ["e3e4"])
            self.assertEqual(app._active_engine_side, BLACK)
            started = len(engine.started)

            app.undo_move()
            self.assertEqual(app.history, [])
            self.assertTrue(app.paused)
            self.assertEqual(app._active_engine_side, None)
            self.assertEqual(len(engine.started), started)
        finally:
            app.engine.close()

    def test_undo_on_later_round_removes_only_current_human_move(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            app._apply_engine_bestmove(EngineEvent("bestmove", "bestmove b7b0"))
            app.handle_square_click(2, 1)
            app.handle_square_click(6, 1)
            self.assertEqual(app.history, ["e3e4", "b7b0", "b2b6"])
            app.undo_move()
            self.assertEqual(app.history, ["e3e4", "b7b0"])
            self.assertEqual(app.position.side_text, "w")
        finally:
            app.engine.close()

    def test_scores_keep_their_side_and_use_score_colors(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.search_side = BLACK
            self.assertEqual(app._red_score(-2), 2)
            app.side_scores[RED] = 339
            app.side_scores[BLACK] = -339
            self.assertEqual(
                app._seat_score_display(RED),
                ("+339", SCORE_RED_TEXT),
            )
            self.assertEqual(
                app._seat_score_display(BLACK),
                ("-339", SCORE_BLACK_TEXT),
            )
            app.side_scores[BLACK] = -(1_000_000 - 7)
            self.assertEqual(
                app._seat_score_display(BLACK),
                ("负 · 7着", SCORE_BLACK_TEXT),
            )
        finally:
            app.engine.close()

    def test_computer_seats_keep_independent_scores(self):
        black_engine = FakeEngine()
        red_engine = FakeEngine()
        app = ChessApp(black_engine, show_window=False)
        app.engines[RED] = red_engine
        try:
            app.set_side_controller(RED, True)
            red_engine.events = [
                EngineEvent(
                    "info",
                    "info depth 2 score 128 nodes 200 time 4",
                    red_engine.search_calls,
                ),
                EngineEvent(
                    "bestmove",
                    "bestmove e3e4",
                    red_engine.search_calls,
                ),
            ]
            app.process_engine_events()
            self.assertEqual(
                app._seat_score_display(RED),
                ("+128", SCORE_RED_TEXT),
            )

            black_engine.events = [
                EngineEvent(
                    "info",
                    "info depth 3 score -25 nodes 300 time 6",
                    black_engine.search_calls,
                ),
            ]
            app.process_engine_events()
            self.assertEqual(
                app._seat_score_display(BLACK),
                ("-25", SCORE_BLACK_TEXT),
            )
            self.assertEqual(
                app._seat_score_display(RED),
                ("+128", SCORE_RED_TEXT),
            )

            black_engine.events = [
                EngineEvent(
                    "bestmove",
                    "bestmove b7b0",
                    black_engine.search_calls,
                ),
            ]
            app.process_engine_events()
            self.assertIsNone(app._seat_score_display(RED))
            self.assertEqual(
                app._seat_score_display(BLACK),
                ("-25", SCORE_BLACK_TEXT),
            )
        finally:
            black_engine.close()
            red_engine.close()

    def test_third_repetition_ends_the_game_and_redo_restores_it(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            def play_cycle():
                app.handle_square_click(0, 7)
                app.handle_square_click(2, 6)
                app._apply_engine_bestmove(
                    EngineEvent("bestmove", "bestmove h9g7")
                )
                app.handle_square_click(2, 6)
                app.handle_square_click(0, 7)
                app._apply_engine_bestmove(
                    EngineEvent("bestmove", "bestmove g7h9")
                )

            play_cycle()
            self.assertFalse(app.game_over)
            play_cycle()

            self.assertTrue(app.game_over)
            self.assertEqual(app.rule_decision.reason, "repetition_draw")
            self.assertEqual(app.status, "重复局面，和棋")
            self.assertEqual(len(app.rule_history), 8)
            self.assertIn("set: simplified_anti_repetition_v1", app.diagnostic_report())

            history_before_clicks = list(app.history)
            app.handle_square_click(0, 7)
            app.handle_square_click(2, 6)
            self.assertEqual(app.history, history_before_clicks)
            self.assertFalse(app.awaiting_engine)

            app.undo_move()
            self.assertFalse(app.game_over)
            self.assertIsNone(app.rule_decision)
            app.redo_move()
            self.assertTrue(app.game_over)
            self.assertEqual(app.rule_decision.reason, "repetition_draw")
        finally:
            app.engine.close()

    def test_iteration_metrics_use_per_layer_deltas_and_full_totals(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.search_side = BLACK
            trace = SearchTrace((), START_FEN, BLACK, 3)
            trace.info_lines.extend(
                (
                    "info depth 1 score -100 nodes 100 time 1 pv b7b0",
                    "info depth 2 score -150 nodes 180 time 5 pv b7b0 c3c4",
                )
            )

            rows, total_nodes, total_time = app._iteration_metrics(trace)

            self.assertEqual(rows[0], (1, 100, 100, 1, 100_000.0))
            self.assertEqual(rows[1], (2, 150, 80, 4, 20_000.0))
            self.assertEqual(total_nodes, 180)
            self.assertEqual(total_time, 5)
        finally:
            app.engine.close()

    def test_deep_search_keeps_the_latest_rows_in_order(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            rows = [
                (depth, depth * 10, depth * 100, depth, 100_000.0)
                for depth in range(1, 15)
            ]

            visible = app._visible_iteration_rows(rows)

            self.assertTrue(visible)
            self.assertLessEqual(len(visible), len(rows))
            self.assertEqual(list(visible), list(rows)[-len(visible):])
        finally:
            app.engine.close()

    def test_redo_restores_multiple_rounds_and_their_search_records(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            app._apply_engine_bestmove(EngineEvent("bestmove", "bestmove b7b0"))
            app.handle_square_click(2, 1)
            app.handle_square_click(6, 1)
            app._apply_engine_bestmove(EngineEvent("bestmove", "bestmove b9c7"))
            full_history = list(app.history)
            full_traces = list(app.search_traces)

            app.undo_move()
            self.assertEqual(app.history, full_history[:2])
            app.undo_move()
            self.assertEqual(app.history, [])
            self.assertEqual(app.search_traces, [])

            app.handle_event(
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN,
                    button=1,
                    pos=app.redo_button.center,
                )
            )
            self.assertEqual(app.history, full_history[:2])
            self.assertEqual(len(app.search_traces), 1)
            app.handle_event(
                pygame.event.Event(
                    pygame.KEYDOWN,
                    key=pygame.K_y,
                    mod=pygame.KMOD_CTRL,
                )
            )
            self.assertEqual(app.history, full_history)
            self.assertEqual(app.search_traces, full_traces)
            self.assertEqual(app.redo_stack, [])
        finally:
            app.engine.close()

    def test_undo_and_redo_restore_search_evaluation_and_variation(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            first_search = engine.search_calls
            engine.events = [
                EngineEvent(
                    "info",
                    "info depth 2 score -18 nodes 200 time 4 pv b7b0",
                    first_search,
                ),
                EngineEvent(
                    "bestmove",
                    "bestmove b7b0",
                    first_search,
                ),
            ]
            app.process_engine_events()
            first_score = app._seat_score_display(BLACK)
            first_variation = tuple(
                move.text
                for move in app.engine_info.get("pv_cn", ())
            )

            app.handle_square_click(2, 1)
            app.handle_square_click(6, 1)
            second_search = engine.search_calls
            engine.events = [
                EngineEvent(
                    "info",
                    "info depth 3 score -25 nodes 320 time 7 pv b9c7",
                    second_search,
                ),
                EngineEvent(
                    "bestmove",
                    "bestmove b9c7",
                    second_search,
                ),
            ]
            app.process_engine_events()
            second_score = app._seat_score_display(BLACK)
            second_variation = tuple(
                move.text
                for move in app.engine_info.get("pv_cn", ())
            )
            full_history = list(app.history)

            app.undo_move()
            self.assertEqual(app.history, full_history[:2])
            self.assertEqual(app._seat_score_display(BLACK), first_score)
            self.assertEqual(
                tuple(
                    move.text
                    for move in app.engine_info.get("pv_cn", ())
                ),
                first_variation,
            )

            app.undo_move()
            self.assertEqual(app.history, [])

            app.redo_move()
            self.assertEqual(app.history, full_history[:2])
            self.assertEqual(app._seat_score_display(BLACK), first_score)
            self.assertEqual(
                tuple(
                    move.text
                    for move in app.engine_info.get("pv_cn", ())
                ),
                first_variation,
            )

            app.redo_move()
            self.assertEqual(app.history, full_history)
            self.assertEqual(app._seat_score_display(BLACK), second_score)
            self.assertEqual(
                tuple(
                    move.text
                    for move in app.engine_info.get("pv_cn", ())
                ),
                second_variation,
            )
        finally:
            app.engine.close()

    def test_redo_replays_each_restored_move_then_clears(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.side_is_computer[BLACK] = False
            app.handle_square_click(2, 7)
            app.handle_square_click(2, 4)
            app.handle_square_click(9, 7)
            app.handle_square_click(7, 6)
            app.undo_move()
            self.assertEqual(app.history, [])

            app.redo_move()

            self.assertEqual(app.history, ["h2e2", "h9g7"])
            self.assertIsNotNone(app.replay_motion)
            self.assertEqual(
                len(app.replay_motion.steps),
                len(app.history),
            )
            first, second = app.replay_motion.steps
            self.assertEqual(
                first.moving_piece // PIECES_PER_SIDE,
                RED,
            )
            self.assertEqual(
                second.moving_piece // PIECES_PER_SIDE,
                BLACK,
            )
            self.assertEqual(
                first.after_position.fen(),
                second.before_position.fen(),
            )
            app.draw()
            later_ms = app.replay_motion.started_ms + 24 * 60 * 60 * 1000
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=later_ms,
            ):
                app.draw()
            self.assertIsNone(app.replay_motion)
        finally:
            app.engine.close()

    def test_redo_of_a_capture_keeps_capture_feedback(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.side_is_computer[BLACK] = False
            app.handle_square_click(2, 7)
            app.handle_square_click(2, 4)
            app.handle_square_click(9, 7)
            app.handle_square_click(7, 6)
            app.handle_square_click(2, 4)
            app.handle_square_click(6, 4)
            app.undo_move()
            self.assertEqual(app.history, ["h2e2", "h9g7"])

            app.redo_move()

            self.assertEqual(app.history[-1], "e2e6")
            self.assertIsNotNone(app.replay_motion)
            self.assertTrue(app.capture_effects)
            self.assertGreaterEqual(
                app.capture_effects[0].started_ms,
                app.replay_motion.started_ms
                + app.replay_motion.movement_ms,
            )
            arrival_ms = app.capture_effects[0].started_ms
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=arrival_ms + 50,
            ):
                app.draw()
            self.assertTrue(app.capture_effects)
        finally:
            app.engine.close()

    def test_undo_replays_removed_moves_in_reverse_order(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.side_is_computer[BLACK] = False
            app.handle_square_click(2, 7)
            app.handle_square_click(2, 4)
            app.handle_square_click(9, 7)
            app.handle_square_click(7, 6)

            app.undo_move()

            self.assertEqual(app.history, [])
            self.assertIsNotNone(app.replay_motion)
            first, second = app.replay_motion.steps
            self.assertEqual(
                first.moving_piece // PIECES_PER_SIDE,
                BLACK,
            )
            self.assertEqual(
                second.moving_piece // PIECES_PER_SIDE,
                RED,
            )
            self.assertEqual(
                first.after_position.fen(),
                second.before_position.fen(),
            )
            self.assertEqual(
                second.after_position.fen(),
                START_FEN,
            )
            self.assertEqual(app.capture_effects, [])
            app.draw()
        finally:
            app.engine.close()

    def test_undo_of_a_capture_only_reverses_the_move(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.side_is_computer[BLACK] = False
            app.handle_square_click(2, 7)
            app.handle_square_click(2, 4)
            app.handle_square_click(9, 7)
            app.handle_square_click(7, 6)
            app.handle_square_click(2, 4)
            app.handle_square_click(6, 4)

            app.undo_move()

            self.assertEqual(app.history, ["h2e2", "h9g7"])
            self.assertIsNotNone(app.replay_motion)
            self.assertEqual(app.capture_effects, [])
            app.draw()
        finally:
            app.engine.close()

    def test_new_move_clears_redo_and_redo_during_search_searches_again(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            app.undo_move()
            app.handle_square_click(0, 0)
            app.handle_square_click(1, 0)

            self.assertEqual(app.redo_stack, [])

            app.reset_game()
            engine.started.clear()
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            app.undo_move()
            app.redo_move()

            self.assertEqual(app.history, ["e3e4"])
            self.assertTrue(app.awaiting_engine)
            self.assertEqual(
                engine.started[-1],
                (("e3e4",), DEFAULT_SEARCH_DEPTH, None),
            )
            self.assertEqual(len(engine.started), 2)
        finally:
            app.engine.close()

    def test_diagnostics_keep_each_engine_iteration_and_bestmove(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.search_depths[BLACK] = 3
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            first_info = "info depth 1 score -8 nodes 40 time 1 pv b7b0"
            second_info = "info depth 2 score -5 nodes 180 time 4 pv b7b0 c3c4"
            engine.events = [
                EngineEvent("info", first_info),
                EngineEvent("info", second_info),
                EngineEvent("bestmove", "bestmove b7b0"),
            ]

            app.process_engine_events()
            report = app.diagnostic_report()

            self.assertIn("position startpos moves e3e4 b7b0", report)
            self.assertIn("    after_moves: 1", report)
            self.assertIn("    max_depth: 3", report)
            self.assertIn("    " + first_info, report)
            self.assertIn("    " + second_info, report)
            self.assertIn("    bestmove: b7b0", report)

            app.undo_move()
            self.assertEqual(app.search_traces, [])
        finally:
            app.engine.close()

    def test_copy_diagnostics_button_places_report_on_clipboard(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            app.current_search_trace.info_lines.append(
                "info depth 1 score 0 nodes 12 time 0 pv b7b0"
            )
            with patch(
                "chinese_chess.gui._copy_to_clipboard",
                return_value=True,
            ) as clipboard:
                app.handle_event(
                    pygame.event.Event(
                        pygame.MOUSEBUTTONDOWN,
                        button=1,
                        pos=app.copy_diagnostics_button.center,
                    )
                )

            self.assertEqual(app.copy_button_text, "已复制")
            copied = clipboard.call_args.args[0]
            self.assertIn("position startpos moves e3e4", copied)
            self.assertIn("bestmove: <searching>", copied)
            self.assertIn("info depth 1 score 0 nodes 12", copied)
        finally:
            app.engine.close()

    def test_load_real_opening_restores_history_and_accepts_next_move(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            opening = load_single_opening(REAL_OPENING_PATH)
            with patch(
                "chinese_chess.gui._choose_game_file",
                return_value=REAL_OPENING_PATH,
            ):
                self.assertTrue(app.load_game_file())

            self.assertEqual(
                app.position.fen(),
                opening_position(opening).fen(),
            )
            self.assertEqual(tuple(app.history), opening.moves)
            self.assertEqual(len(app.history_notation), 12)
            self.assertEqual(app.position.side_text, "w")
            self.assertFalse(app.game_over)
            self.assertFalse(app.awaiting_engine)
            self.assertIn("wxf_real_001", app.status)

            move = app.legal_moves[0]
            app.handle_square_click(
                move.from_square // BOARD_WIDTH,
                move.from_square % BOARD_WIDTH,
            )
            app.handle_square_click(
                move.to_square // BOARD_WIDTH,
                move.to_square % BOARD_WIDTH,
            )

            self.assertEqual(len(app.history), 13)
            self.assertEqual(
                engine.started[-1][0],
                tuple(app.history),
            )
        finally:
            app.engine.close()

    def test_load_black_to_move_starts_engine(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "one_move.json"
                path.write_text(
                    json.dumps(
                        {
                            "openings": [
                                {
                                    "name": "one_move",
                                    "source": "test",
                                    "moves": ["h2e2"],
                                }
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
                with patch(
                    "chinese_chess.gui._choose_game_file",
                    return_value=path,
                ):
                    self.assertTrue(app.load_game_file())

            self.assertEqual(app.history, ["h2e2"])
            self.assertTrue(app.awaiting_engine)
            self.assertEqual(engine.started[-1][0], ("h2e2",))
        finally:
            app.engine.close()

    def test_bad_load_keeps_current_game_unchanged(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            before = (
                app.position.fen(),
                list(app.history),
                app.awaiting_engine,
            )
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "bundle.json"
                path.write_text(
                    json.dumps(
                        {
                            "openings": [
                                {"name": "a", "moves": []},
                                {"name": "b", "moves": []},
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
                with patch(
                    "chinese_chess.gui._choose_game_file",
                    return_value=path,
                ):
                    self.assertFalse(app.load_game_file())

            self.assertEqual(
                (
                    app.position.fen(),
                    list(app.history),
                    app.awaiting_engine,
                ),
                before,
            )
            self.assertIn("载入失败", app.status)
        finally:
            app.engine.close()

    def test_load_button_opens_file_picker(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            with patch(
                "chinese_chess.gui._choose_game_file",
                return_value=None,
            ) as picker:
                app.handle_event(
                    pygame.event.Event(
                        pygame.MOUSEBUTTONDOWN,
                        button=1,
                        pos=app.load_button.center,
                    )
                )

            picker.assert_called_once()
        finally:
            app.engine.close()

    def test_each_side_can_change_controller_without_resetting_the_game(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.set_side_controller(BLACK, False)
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            self.assertEqual(app.history, ["e3e4"])
            self.assertFalse(app.awaiting_engine)

            app.handle_square_click(6, 0)
            app.handle_square_click(5, 0)
            self.assertEqual(len(app.history), 2)
            self.assertEqual(app.position.side_text, "w")

            app.set_side_controller(RED, True)
            self.assertTrue(app.awaiting_engine)
            self.assertEqual(engine.started[-1][0], tuple(app.history))
            app.set_side_controller(RED, False)
            self.assertFalse(app.awaiting_engine)
            self.assertEqual(len(app.history), 2)
        finally:
            app.engine.close()

    def test_two_computers_alternate_automatically(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.set_side_controller(RED, True)
            self.assertEqual(app._active_engine_side, RED)
            self.assertEqual(engine.started[-1][0], ())

            app._apply_engine_bestmove(
                EngineEvent(
                    "bestmove",
                    "bestmove e3e4",
                    engine.search_calls,
                )
            )
            self.assertEqual(app.history, ["e3e4"])
            self.assertEqual(app._active_engine_side, BLACK)
            self.assertEqual(engine.started[-1][0], ("e3e4",))

            app._apply_engine_bestmove(
                EngineEvent(
                    "bestmove",
                    "bestmove b7b0",
                    engine.search_calls,
                )
            )
            self.assertEqual(app.history, ["e3e4", "b7b0"])
            self.assertEqual(app._active_engine_side, RED)
            self.assertEqual(engine.started[-1][0], ("e3e4", "b7b0"))
        finally:
            app.engine.close()

    def test_pause_stops_search_adopts_its_move_and_waits_for_continue(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.set_side_controller(RED, True)
            app._apply_engine_bestmove(
                EngineEvent(
                    "bestmove",
                    "bestmove e3e4",
                    engine.search_calls,
                )
            )
            self.assertEqual(app._active_engine_side, BLACK)
            black_search_id = engine.search_calls

            app.handle_event(
                pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)
            )
            self.assertTrue(app.paused)
            self.assertGreaterEqual(engine.stopped, 1)
            engine.events = [
                EngineEvent(
                    "bestmove",
                    "bestmove b7b0",
                    black_search_id,
                )
            ]
            app.process_engine_events()

            self.assertEqual(app.history, ["e3e4", "b7b0"])
            self.assertTrue(app.paused)
            self.assertFalse(app.awaiting_engine)
            self.assertIsNone(app._active_engine_side)
            started_while_paused = len(engine.started)

            app.handle_event(
                pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)
            )
            self.assertFalse(app.paused)
            self.assertEqual(app._active_engine_side, RED)
            self.assertEqual(len(engine.started), started_while_paused + 1)
        finally:
            app.engine.close()

    def test_pause_button_blocks_human_input_until_continued(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.handle_event(
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN,
                    button=1,
                    pos=app.stop_button.center,
                )
            )
            self.assertTrue(app.paused)
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            self.assertEqual(app.history, [])

            app.handle_event(
                pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)
            )
            self.assertFalse(app.paused)
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            self.assertEqual(app.history, ["e3e4"])
            self.assertTrue(app.awaiting_engine)
        finally:
            app.engine.close()

    def test_pause_survives_undo_redo_settings_reset_and_load(self):
        engine = FakeEngine()
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.npz"
            model.write_bytes(b"fake model")
            app = ChessApp(
                engine,
                nnue_model=model,
                show_window=False,
            )
            try:
                app.set_side_controller(RED, True)
                app._apply_engine_bestmove(
                    EngineEvent(
                        "bestmove",
                        "bestmove e3e4",
                        engine.search_calls,
                    )
                )
                app._apply_engine_bestmove(
                    EngineEvent(
                        "bestmove",
                        "bestmove b7b0",
                        engine.search_calls,
                    )
                )
                app.toggle_pause()
                self.assertTrue(app.paused)
                started = len(engine.started)

                app.undo_move()
                self.assertTrue(app.paused)
                self.assertEqual(app.history, [])
                self.assertEqual(len(engine.started), started)

                app.redo_move()
                self.assertTrue(app.paused)
                self.assertEqual(len(app.history), 2)
                self.assertEqual(len(engine.started), started)

                app.set_side_controller(RED, False)
                app.set_side_controller(RED, True)
                app._set_side_evaluator(RED, "nnue")
                self.assertTrue(app.paused)
                self.assertEqual(len(engine.started), started)

                app.reset_game()
                self.assertTrue(app.paused)
                self.assertEqual(app.history, [])
                self.assertEqual(len(engine.started), started)

                opening = load_single_opening(REAL_OPENING_PATH)
                app._load_opening(opening)
                self.assertTrue(app.paused)
                self.assertEqual(len(app.history), len(opening.moves))
                self.assertEqual(len(engine.started), started)

                app.toggle_pause()
                self.assertFalse(app.paused)
                self.assertEqual(app._active_engine_side, RED)
                self.assertEqual(len(engine.started), started + 1)
            finally:
                app.engine.close()

    def test_pause_survives_terminal_result_and_undo(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.set_side_controller(RED, True)
            app._apply_engine_bestmove(
                EngineEvent(
                    "bestmove",
                    "bestmove e3e4",
                    engine.search_calls,
                )
            )
            self.assertEqual(app._active_engine_side, BLACK)
            app.toggle_pause()
            app.legal_moves = []
            app._apply_engine_bestmove(
                EngineEvent(
                    "bestmove",
                    "bestmove none",
                    engine.search_calls,
                )
            )
            self.assertTrue(app.game_over)
            self.assertTrue(app.paused)
            started = len(engine.started)

            app.undo_move()
            self.assertFalse(app.game_over)
            self.assertTrue(app.paused)
            self.assertEqual(app._active_engine_side, None)
            self.assertEqual(len(engine.started), started)

            app.toggle_pause()
            self.assertFalse(app.paused)
            self.assertEqual(app._active_engine_side, RED)
            self.assertEqual(len(engine.started), started + 1)
        finally:
            app.engine.close()

    def test_results_from_a_cancelled_search_cannot_move_after_switching(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.set_side_controller(BLACK, False)
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            app.set_side_controller(BLACK, True)
            cancelled_id = engine.search_calls
            app.set_side_controller(BLACK, False)
            app.set_side_controller(BLACK, True)
            active_id = engine.search_calls
            self.assertNotEqual(cancelled_id, active_id)

            engine.events = [
                EngineEvent("bestmove", "bestmove b7b0", cancelled_id)
            ]
            app.process_engine_events()
            self.assertEqual(app.history, ["e3e4"])
            self.assertTrue(app.awaiting_engine)

            engine.events = [
                EngineEvent("bestmove", "bestmove b7b0", active_id)
            ]
            app.process_engine_events()
            self.assertEqual(app.history, ["e3e4", "b7b0"])
            self.assertFalse(app.awaiting_engine)
            self.assertEqual(app.engine_info, {})
            self.assertIsNone(app.current_search_trace)
        finally:
            app.engine.close()

    def test_red_and_black_computers_keep_independent_evaluators(self):
        black_engine = FakeEngine()
        red_engine = FakeEngine()
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.npz"
            model.write_bytes(b"fake model")
            app = ChessApp(
                black_engine,
                nnue_model=model,
                show_window=False,
            )
            app.engines[RED] = red_engine
            try:
                app.set_side_controller(RED, True)
                app._set_side_evaluator(RED, "nnue")
                self.assertEqual(red_engine.evaluator, model.resolve())
                self.assertEqual(app.side_evaluator[BLACK], "baseline")

                app._apply_engine_bestmove(
                    EngineEvent(
                        "bestmove",
                        "bestmove e3e4",
                        red_engine.search_calls,
                    )
                )
                self.assertEqual(app._active_engine_side, BLACK)
                self.assertIsNone(black_engine.evaluator)

                app._set_side_evaluator(BLACK, "nnue")
                self.assertEqual(black_engine.evaluator, model.resolve())
                self.assertEqual(red_engine.evaluator, model.resolve())
                self.assertIsNot(red_engine, black_engine)
            finally:
                black_engine.close()
                red_engine.close()

    def test_round_number_and_dense_history_remain_stable_while_browsing(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            self.assertEqual(app._current_round_number(), 1)
            app.history_notation = [
                ChineseMove(
                    "兵五进一" if index % 2 == 0 else "卒5进1",
                    RED if index % 2 == 0 else BLACK,
                )
                for index in range(80)
            ]
            app.engine_info = {"score": 0, "pv_cn": ()}
            app.draw()
            self.assertEqual(app._current_round_number(), 41)
            self.assertGreater(app.history_visible_rows, 0)
            self.assertLess(
                app.history_visible_rows * 2,
                len(app.history_notation),
            )

            app.handle_event(
                pygame.event.Event(pygame.KEYDOWN, key=pygame.K_PAGEUP)
            )
            self.assertFalse(app.history_follow_latest)
            browsed_row = app.history_first_row
            app.history_notation.extend(
                (ChineseMove("炮二平五", RED), ChineseMove("炮8平5", BLACK))
            )
            app.draw()
            self.assertEqual(app.history_first_row, browsed_row)

            app.handle_event(
                pygame.event.Event(pygame.KEYDOWN, key=pygame.K_END)
            )
            app.draw()
            self.assertTrue(app.history_follow_latest)
        finally:
            app.engine.close()

    def test_analysis_updates_do_not_move_the_history_region(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.draw()
            empty_top = app.history_viewport.top
            app.engine_info = {
                "score": 21,
                "pv_cn": (ChineseMove("炮二平五", RED),),
            }
            app.draw()
            info_top = app.history_viewport.top
            app.engine_info = {}
            app.draw()
            self.assertEqual(info_top, empty_top)
            self.assertEqual(app.history_viewport.top, empty_top)
        finally:
            app.engine.close()

    def test_middle_panel_separates_analysis_from_history(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.draw()

            self.assertLess(INFO_DIVIDER_Y, INFO_HISTORY_TOP)
            self.assertEqual(
                app.screen.get_at((PANEL_LEFT + 12, INFO_DIVIDER_Y))[:3],
                PANEL_BORDER,
            )
            self.assertGreater(app.history_visible_rows, 0)
            self.assertLess(app.history_viewport.bottom, app.undo_button.top)
        finally:
            app.engine.close()

    def test_completed_search_stays_visible_until_the_next_search_starts(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.search_depths[BLACK] = 3
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            engine.events = [
                EngineEvent(
                    "info",
                    "info depth 2 score -18 nodes 200 time 4 pv b7b0",
                    engine.search_calls,
                ),
                EngineEvent(
                    "bestmove",
                    "bestmove b7b0",
                    engine.search_calls,
                ),
            ]
            app.process_engine_events()

            completed = app.search_traces[-1]
            self.assertIsNone(app.current_search_trace)
            self.assertEqual(app.engine_info["score"], -18)
            self.assertEqual(
                app._seat_score_display(BLACK),
                ("-18", SCORE_BLACK_TEXT),
            )
            self.assertIs(app._display_search_trace(), completed)
            app.draw()

            app.handle_square_click(2, 1)
            app.handle_square_click(6, 1)
            self.assertEqual(app.engine_info, {})
            self.assertIsNone(app._seat_score_display(BLACK))
            self.assertIsNotNone(app.current_search_trace)
            self.assertIsNot(
                app._display_search_trace(),
                completed,
            )
        finally:
            app.engine.close()

    def test_nobestmove_on_legal_position_does_not_end_the_game(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            self.assertTrue(app.legal_moves)
            engine.events = [
                EngineEvent(
                    "bestmove",
                    "nobestmove",
                    engine.search_calls,
                )
            ]
            app.process_engine_events()

            self.assertFalse(app.game_over)
            self.assertIsNone(app.rule_decision)
            self.assertEqual(app.history, ["e3e4"])
            self.assertTrue(app.legal_moves)
        finally:
            app.engine.close()

    def test_variation_is_enabled_by_default_and_can_be_toggled(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            self.assertTrue(app.variation_enabled)
            app.handle_event(
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN,
                    button=1,
                    pos=app.variation_button.center,
                )
            )
            self.assertFalse(app.variation_enabled)
            app.toggle_variation()
            self.assertTrue(app.variation_enabled)
        finally:
            app.engine.close()

    def test_gui_requests_candidates_and_applies_selected_variation(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            engine.defer_variation = True
            app.variation_config = RootPerturbationConfig(
                enabled=True,
                seed=17,
                score_margin_cp=20,
            )
            legal = app.position.legal_moves()
            best = legal[0]
            selected = legal[1]
            app.set_side_controller(RED, True)
            search_id = engine.search_calls
            engine.events = [
                EngineEvent(
                    "info",
                    "info depth 4 score 0 nodes 100 time 1 pv {}".format(
                        best.coordinate()
                    ),
                    search_id,
                ),
                EngineEvent(
                    "bestmove",
                    "bestmove {}".format(best.coordinate()),
                    search_id,
                ),
            ]

            app.process_engine_events()

            self.assertEqual(app.history, [])
            self.assertEqual(len(engine.candidate_requests), 1)
            event = RootPerturbationEvent(
                ply=1,
                best_move=best.coordinate(),
                selected_move=selected.coordinate(),
                search_score=0,
                anchor_score=10,
                selected_score=8,
                score_gap_cp=2,
                roll=0.05,
                candidate_depth=6,
                candidate_limit=8,
                margin_cp=20,
                candidate_source="hot_tt_depth6",
                candidates=(
                    (best.coordinate(), 10, 0),
                    (selected.coordinate(), 8, 2),
                ),
            )
            engine.events = [
                EngineEvent(
                    "rootcandidate",
                    "rootcandidate "
                    + json.dumps(
                        event.as_dict(),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                ),
                EngineEvent("rootcandidates", "rootcandidatesok"),
            ]

            app.process_engine_events()

            self.assertEqual(app.history, [selected.coordinate()])
            self.assertEqual(len(app.variation_events), 1)
            self.assertEqual(
                app.variation_events[0].selected_move,
                selected.coordinate(),
            )
        finally:
            app.engine.close()


if __name__ == "__main__":
    unittest.main()
