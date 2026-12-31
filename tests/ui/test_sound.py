import os
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from chinese_chess.core.layout import BLACK
from chinese_chess.ui.play_window import ChessApp


class RecordingSound:
    def __init__(self):
        self.played = []

    def play(self, kind):
        self.played.append(kind)


class SilentEngine:
    def start_search(self, *_args, **_kwargs):
        raise AssertionError("engine should not search")

    def cancel_search(self):
        pass

    def close(self):
        pass


class GuiSoundTests(unittest.TestCase):
    def test_move_sound_waits_for_piece_arrival(self):
        clock = [1.0]
        sound = RecordingSound()
        app = ChessApp(
            SilentEngine(),
            show_window=False,
            sound=sound,
            clock=lambda: clock[0],
        )
        self.addCleanup(app.engine.close)
        app.set_side_controller(BLACK, False)
        app.handle_square_click(3, 4)
        app.handle_square_click(4, 4)
        app.draw()
        self.assertEqual(sound.played, [])
        clock[0] += 1.0
        app.draw()
        self.assertEqual(sound.played, ["move"])

    def test_undo_is_quiet_and_redo_plays_new_arrival(self):
        clock = [1.0]
        sound = RecordingSound()
        app = ChessApp(
            SilentEngine(),
            show_window=False,
            sound=sound,
            clock=lambda: clock[0],
        )
        self.addCleanup(app.engine.close)
        app.set_side_controller(BLACK, False)
        app.handle_square_click(3, 4)
        app.handle_square_click(4, 4)
        clock[0] += 1.0
        app.draw()
        sound.played.clear()

        clock[0] += 1.0
        app.undo_move()
        clock[0] += 1.0
        app.draw()
        self.assertEqual(sound.played, [])

        app.redo_move()
        app.draw()
        self.assertEqual(sound.played, [])
        clock[0] += 1.0
        app.draw()
        self.assertEqual(sound.played, ["move"])


if __name__ == "__main__":
    unittest.main()
