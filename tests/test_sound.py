import os
import unittest
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

from chinese_chess import sound, sound_wood
from chinese_chess.engine_client import EngineEvent
from chinese_chess.gui import ChessApp
from chinese_chess.layout import BLACK
from chinese_chess.position import Position


class RecordingSound:
    def __init__(self):
        self.played = []

    def play(self, kind):
        self.played.append(kind)


class SoundTests(unittest.TestCase):
    def test_generated_waves_are_non_silent(self):
        for module in (sound, sound_wood):
            for name in ("_move_samples", "_capture_samples", "_win_samples"):
                samples = getattr(module, name)()
                self.assertGreater(len(samples), 0)
                self.assertTrue(any(sample != 0 for sample in samples))

    def test_sound_bank_loads_all_cues(self):
        for bank_type in (sound.SoundBank, sound_wood.SoundBank):
            bank = bank_type()
            self.assertTrue(bank.available)
            for kind in ("move", "capture", "win"):
                bank.play(kind)

    def test_two_styles_are_actually_different(self):
        self.assertNotEqual(sound._move_samples(), sound_wood._move_samples())
        self.assertNotEqual(sound._capture_samples(), sound_wood._capture_samples())


class FakeEngine:
    def start_search(
        self,
        moves,
        depth=3,
        time_limit=None,
        mate_policy="shortest",
    ):
        pass

    def cancel_search(self):
        pass

    def stop_search(self):
        pass

    def poll_events(self):
        return []

    def close(self):
        pass


class GuiSoundTests(unittest.TestCase):
    FAR_FUTURE_MS = 24 * 60 * 60 * 1000

    def test_quiet_move_plays_move_cue(self):
        sound = RecordingSound()
        app = ChessApp(FakeEngine(), show_window=False, sound=sound)
        try:
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=1000,
            ):
                app.handle_square_click(3, 4)
                app.handle_square_click(4, 4)
            self.assertEqual(sound.played, [])
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=1000,
            ):
                app.draw()
            self.assertEqual(sound.played, [])
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=self.FAR_FUTURE_MS,
            ):
                app.draw()
            self.assertEqual(sound.played, ["move"])
        finally:
            app.engine.close()

    def test_engine_capture_plays_capture_cue(self):
        sound = RecordingSound()
        app = ChessApp(FakeEngine(), show_window=False, sound=sound)
        try:
            app.position = Position.from_fen(
                "5k3/r8/9/9/9/R8/9/9/9/4K4 b - - 0 1"
            )
            app.legal_moves = app.position.legal_moves()
            app.awaiting_engine = True
            capture = next(
                move
                for move in app.legal_moves
                if app.position.piece_at(move.to_square) is not None
            )
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=1000,
            ):
                app._apply_engine_bestmove(
                    EngineEvent("bestmove", "bestmove " + capture.coordinate())
                )
            self.assertEqual(sound.played, [])
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=self.FAR_FUTURE_MS,
            ):
                app.draw()
            self.assertEqual(sound.played, ["capture"])
        finally:
            app.engine.close()

    def test_redo_replays_ordered_landing_sounds_while_undo_stays_quiet(self):
        sound = RecordingSound()
        app = ChessApp(FakeEngine(), show_window=False, sound=sound)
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
                app.handle_square_click(2, 4)
                app.handle_square_click(6, 4)
                app.handle_square_click(9, 1)
                app.handle_square_click(7, 2)
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=self.FAR_FUTURE_MS,
            ):
                app.draw()
            self.assertEqual(
                sound.played,
                ["move", "move", "capture", "move"],
            )
            sound.played.clear()

            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=2000,
            ):
                app.undo_move()
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=self.FAR_FUTURE_MS,
            ):
                app.draw()
            self.assertEqual(sound.played, [])

            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=3000,
            ):
                app.redo_move()
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=3000,
            ):
                app.draw()
            self.assertEqual(sound.played, [])
            with patch(
                "chinese_chess.gui.pygame.time.get_ticks",
                return_value=self.FAR_FUTURE_MS,
            ):
                app.draw()
            self.assertEqual(sound.played, ["capture", "move"])
        finally:
            app.engine.close()

    def test_engine_no_move_plays_win_cue(self):
        sound = RecordingSound()
        app = ChessApp(FakeEngine(), show_window=False, sound=sound)
        try:
            app.position = Position.from_fen(
                "3rkr3/9/9/9/9/9/9/9/9/4K4 w - - 0 1"
            )
            app.legal_moves = app.position.legal_moves()
            app.awaiting_engine = True
            app._apply_engine_bestmove(EngineEvent("bestmove", "bestmove none"))
            self.assertEqual(sound.played, ["win"])
        finally:
            app.engine.close()

    def test_both_banks_drive_the_same_gui_cues(self):
        for bank in (sound.SoundBank(), sound_wood.SoundBank()):
            app = ChessApp(FakeEngine(), show_window=False, sound=bank)
            try:
                app.handle_square_click(3, 4)
                app.handle_square_click(4, 4)
                self.assertEqual(app.history, ["e3e4"])
            finally:
                app.engine.close()

    def test_click_switches_sound_style_and_cue_source(self):
        recorder = RecordingSound()
        app = ChessApp(FakeEngine(), show_window=False, sound=recorder)
        try:
            self.assertEqual(app.sound_style, "classic")
            app.handle_event(
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN,
                    button=1,
                    pos=app.sound_wood_button.center,
                )
            )
            self.assertEqual(app.sound_style, "wood")
            self.assertIs(app.sound, app.sound_styles["wood"])
            app.handle_event(
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN,
                    button=1,
                    pos=app.sound_classic_button.center,
                )
            )
            self.assertEqual(app.sound_style, "classic")
        finally:
            app.engine.close()

    def test_sound_style_can_start_as_wood(self):
        app = ChessApp(FakeEngine(), show_window=False, sound_style="wood")
        try:
            self.assertEqual(app.sound_style, "wood")
            self.assertIs(app.sound, app.sound_styles["wood"])
        finally:
            app.engine.close()
