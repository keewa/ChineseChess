import os
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from chinese_chess.gui import (
    APP_ICON_PATH,
    BOARD_BOTTOM,
    BOARD_FRAME_MARGIN,
    BOARD_RIGHT,
    BOARD_TOP,
    PANEL_BOTTOM,
    PANEL_GAP,
    PANEL_LEFT,
    PANEL_MARGIN,
    PANEL_TOP,
    ChessApp,
)
from chinese_chess.layout import BLACK


class FakeEngine:
    def __init__(self):
        self.searching = False
        self.started = []
        self.cancelled = 0

    def start_search(self, moves, depth=3):
        self.searching = True
        self.started.append((tuple(moves), depth))

    def cancel_search(self):
        self.cancelled += 1
        self.searching = False

    def poll_events(self):
        return []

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

    def test_board_frame_and_panel_do_not_overlap(self):
        board_frame_right = BOARD_RIGHT + BOARD_FRAME_MARGIN
        panel_left = PANEL_LEFT - PANEL_MARGIN
        self.assertEqual(panel_left - board_frame_right, PANEL_GAP)
        self.assertEqual(PANEL_TOP, BOARD_TOP - BOARD_FRAME_MARGIN)
        self.assertEqual(PANEL_BOTTOM, BOARD_BOTTOM + BOARD_FRAME_MARGIN)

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
            self.assertEqual(engine.started, [(("e3e4",), 3)])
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

    def test_engine_score_is_converted_to_red_perspective(self):
        engine = FakeEngine()
        app = ChessApp(engine, show_window=False)
        try:
            app.engine_info = {"score": -339}
            app.search_side = BLACK
            self.assertEqual(app._score_display()[0], "红方优势 +3.39")
        finally:
            app.engine.close()


if __name__ == "__main__":
    unittest.main()
