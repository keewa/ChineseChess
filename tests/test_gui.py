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
    DEFAULT_SEARCH_DEPTH,
    DEFAULT_TIME_LIMIT,
    MAX_SEARCH_DEPTH,
    MAX_TIME_LIMIT,
    MIN_SEARCH_DEPTH,
    ChessApp,
)
from chinese_chess.diagnostics import SearchTrace
from chinese_chess.layout import BLACK, BOARD_WIDTH
from chinese_chess.engine_client import EngineEvent
from chinese_chess.openings import load_single_opening, opening_position
from chinese_chess.position import START_FEN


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
        self.events = []

    def start_search(self, moves, depth=3, time_limit=None):
        self.searching = True
        self.started.append((tuple(moves), depth, time_limit))

    def cancel_search(self):
        self.cancelled += 1
        self.searching = False

    def poll_events(self):
        events = self.events
        self.events = []
        return events

    def close(self):
        pass


class GuiTests(unittest.TestCase):
    def test_app_icon_asset_is_available(self):
        self.assertTrue(APP_ICON_PATH.exists())
        self.assertTrue((APP_ICON_PATH.parent / "app-icon.ico").exists())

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
            self.assertEqual(engine.started, [(("e3e4",), 6, None)])
            app.draw()
        finally:
            app.engine.close()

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

    def test_depth_control_clamps_and_search_uses_selected_depth(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.search_depth = MAX_SEARCH_DEPTH - 1
            app.handle_event(
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN,
                    button=1,
                    pos=app.depth_plus_button.center,
                )
            )
            self.assertEqual(app.search_depth, MAX_SEARCH_DEPTH)

            app.reset_game()
            self.assertEqual(app.search_depth, MAX_SEARCH_DEPTH)
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            self.assertEqual(engine.started[-1], (("e3e4",), MAX_SEARCH_DEPTH, None))

            app.search_depth = 1
            app.time_limit = 1.0
            app.handle_event(
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN,
                    button=1,
                    pos=app.depth_minus_button.center,
                )
            )
            self.assertEqual(app.search_depth, MIN_SEARCH_DEPTH)
        finally:
            app.engine.close()

    def test_time_control_uses_seconds_and_keeps_a_valid_search_limit(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            self.assertEqual(app.search_depth, DEFAULT_SEARCH_DEPTH)
            self.assertEqual(app.time_limit, DEFAULT_TIME_LIMIT)

            app.handle_event(
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN,
                    button=1,
                    pos=app.time_plus_button.center,
                )
            )
            self.assertEqual(app.time_limit, 0.5)
            app.handle_event(
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN,
                    button=1,
                    pos=app.time_minus_button.center,
                )
            )
            self.assertEqual(app.time_limit, 0.0)

            app.search_depth = 1
            app.time_limit = 0.0
            app.handle_event(
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN,
                    button=1,
                    pos=app.depth_minus_button.center,
                )
            )
            self.assertEqual(app.search_depth, 1)

            app.search_depth = 0
            app.time_limit = 3.0
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            self.assertEqual(
                engine.started[-1],
                (("e3e4",), MAX_SEARCH_DEPTH, 3.0),
            )

            app.time_limit = MAX_TIME_LIMIT - 0.5
            app.handle_event(
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN,
                    button=1,
                    pos=app.time_plus_button.center,
                )
            )
            self.assertEqual(app.time_limit, MAX_TIME_LIMIT)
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

    def test_engine_score_is_converted_to_red_perspective(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.engine_info = {"score": -339}
            app.search_side = BLACK
            self.assertEqual(app._score_display()[0], "红方优势 +339")
            self.assertEqual(app._red_score(-2), 2)
        finally:
            app.engine.close()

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
            self.assertEqual(engine.started[-1], (("e3e4",), 6, None))
            self.assertEqual(len(engine.started), 2)
        finally:
            app.engine.close()

    def test_diagnostics_keep_each_engine_iteration_and_bestmove(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.search_depth = 3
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


if __name__ == "__main__":
    unittest.main()
