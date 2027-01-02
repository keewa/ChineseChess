import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from chinese_chess.match.engine_client import EngineEvent
from chinese_chess.core.layout import BLACK, RED
from chinese_chess.openings.play_book import PlayBook
from chinese_chess.search import RESOLUTION_STRATEGY, STRATEGY_WIN_SCORE
from chinese_chess.ui.play_window import ChessApp


class FakeEngine:
    def __init__(self):
        self.searching = False
        self.search_calls = 0
        self.cancelled = 0
        self.started = []
        self.events = []

    def start_search(self, moves, depth=3, time_limit=None, mate_policy="shortest"):
        self.search_calls += 1
        self.searching = True
        self.started.append((tuple(moves), depth, time_limit))
        return self.search_calls

    def cancel_search(self):
        self.cancelled += 1
        self.searching = False

    def stop_search(self):
        self.searching = False

    def set_evaluator(self, _model):
        self.searching = False

    def poll_events(self):
        events, self.events = self.events, []
        return events

    def request_root_candidates(self, *_args):
        raise RuntimeError("not used")

    def close(self):
        pass


class GuiBehaviourTests(unittest.TestCase):
    def create_app(self, engine=None, **kwargs):
        engine = engine or FakeEngine()
        app = ChessApp(engine, show_window=False, **kwargs)
        self.addCleanup(engine.close)
        return app, engine

    def test_board_clicks_select_and_move_a_piece(self):
        app, engine = self.create_app()
        app.set_side_controller(BLACK, False)
        app.handle_square_click(3, 4)
        app.handle_square_click(4, 4)
        self.assertIn("moves e3e4", app.diagnostic_report())
        self.assertEqual(engine.search_calls, 0)

    def test_computer_reply_is_applied_after_engine_event(self):
        app, engine = self.create_app()
        app.handle_square_click(3, 4)
        app.handle_square_click(4, 4)
        engine.events.append(
            EngineEvent("bestmove", "bestmove b7b0", engine.search_calls)
        )
        app.process_engine_events()
        self.assertIn("moves e3e4 b7b0", app.diagnostic_report())

    def test_strategy_result_stays_visible_to_the_shared_panel(self):
        app, engine = self.create_app()
        app.handle_square_click(3, 4)
        app.handle_square_click(4, 4)
        engine.events.append(
            EngineEvent(
                "info",
                "info depth 8 score {} nodes 0 time 1 "
                "resolution {} pv b7b0".format(
                    STRATEGY_WIN_SCORE,
                    RESOLUTION_STRATEGY,
                ),
                engine.search_calls,
            )
        )
        app.process_engine_events()

        self.assertEqual(app.side_scores[BLACK], STRATEGY_WIN_SCORE)
        self.assertEqual(
            app.side_resolutions[BLACK],
            RESOLUTION_STRATEGY,
        )
        self.assertEqual(
            app._info_panel_state().side_resolutions[BLACK],
            RESOLUTION_STRATEGY,
        )

    def test_cancelled_search_cannot_move_after_switching_to_human(self):
        app, engine = self.create_app()
        app.handle_square_click(3, 4)
        app.handle_square_click(4, 4)
        search_id = engine.search_calls
        app.set_side_controller(BLACK, False)
        engine.events.append(
            EngineEvent("bestmove", "bestmove b7b0", search_id)
        )
        app.process_engine_events()
        report = app.diagnostic_report()
        self.assertIn("moves e3e4", report)
        self.assertNotIn("b7b0", report)

    def test_pause_blocks_board_input_until_continued(self):
        app, _engine = self.create_app()
        app.set_side_controller(BLACK, False)
        app.toggle_pause()
        app.handle_square_click(3, 4)
        app.handle_square_click(4, 4)
        self.assertNotIn("e3e4", app.diagnostic_report())
        app.toggle_pause()
        app.handle_square_click(3, 4)
        app.handle_square_click(4, 4)
        self.assertIn("e3e4", app.diagnostic_report())

    def test_pause_discards_partial_search_and_resumes_fresh(self):
        app, engine = self.create_app()
        app.handle_square_click(3, 4)
        app.handle_square_click(4, 4)
        old_search_id = engine.search_calls

        app.toggle_pause()
        self.assertEqual(engine.cancelled, 1)
        engine.events.append(
            EngineEvent("bestmove", "bestmove b7b0", old_search_id)
        )
        app.process_engine_events()
        self.assertNotIn("b7b0", app.diagnostic_report())

        app.toggle_pause()
        self.assertEqual(engine.search_calls, old_search_id + 1)
        engine.events.append(
            EngineEvent("bestmove", "bestmove b7b0", engine.search_calls)
        )
        app.process_engine_events()
        self.assertIn("b7b0", app.diagnostic_report())

    def test_opening_book_move_does_not_start_engine_search(self):
        book = PlayBook.from_entries({"": {"e3e4": 1}})
        app, engine = self.create_app(opening_book=book)
        app.set_side_controller(BLACK, False)
        app.set_side_controller(RED, True)
        self.assertIn("e3e4", app.diagnostic_report())
        self.assertEqual(engine.search_calls, 0)

    def test_undo_and_redo_restore_round(self):
        app, _engine = self.create_app()
        app.set_side_controller(BLACK, False)
        app.handle_square_click(3, 4)
        app.handle_square_click(4, 4)
        app.handle_square_click(6, 4)
        app.handle_square_click(5, 4)
        self.assertIn("e3e4 e6e5", app.diagnostic_report())
        app.undo_move()
        self.assertNotIn("e3e4", app.diagnostic_report())
        app.redo_move()
        self.assertIn("e3e4 e6e5", app.diagnostic_report())

    def test_failed_load_keeps_current_position(self):
        app, _engine = self.create_app()
        app.set_side_controller(BLACK, False)
        app.handle_square_click(3, 4)
        app.handle_square_click(4, 4)
        before = app.diagnostic_report()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text("{}", encoding="utf-8")
            self.assertFalse(app.load_game_file(path))
        self.assertEqual(app.diagnostic_report(), before)


if __name__ == "__main__":
    unittest.main()
