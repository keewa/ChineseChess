import os
import unittest
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

from chinese_chess.ui import sound, sound_wood
from chinese_chess.match.engine_client import EngineEvent
from chinese_chess.ui.play_window import ChessApp
from chinese_chess.core.layout import BLACK
from chinese_chess.core.position import Position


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
        clock = [1.0]
        app = ChessApp(
            FakeEngine(),
            show_window=False,
            sound=sound,
            clock=lambda: clock[0],
        )
        try:
            app.handle_square_click(3, 4)
            app.handle_square_click(4, 4)
            self.assertEqual(sound.played, [])
            app.draw()
            self.assertEqual(sound.played, [])
            clock[0] = self.FAR_FUTURE_MS / 1000
            app.draw()
            self.assertEqual(sound.played, ["move"])
        finally:
            app.engine.close()

    def test_engine_capture_plays_capture_cue(self):
        sound = RecordingSound()
        clock = [1.0]
        app = ChessApp(
            FakeEngine(),
            show_window=False,
            sound=sound,
            clock=lambda: clock[0],
        )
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
            app._apply_engine_bestmove(
                EngineEvent("bestmove", "bestmove " + capture.coordinate())
            )
            self.assertEqual(sound.played, [])
            clock[0] = self.FAR_FUTURE_MS / 1000
            app.draw()
            self.assertEqual(sound.played, ["capture"])
        finally:
            app.engine.close()

    def test_redo_replays_ordered_landing_sounds_while_undo_stays_quiet(self):
        sound = RecordingSound()
        clock = [1.0]
        app = ChessApp(
            FakeEngine(),
            show_window=False,
            sound=sound,
            clock=lambda: clock[0],
        )
        try:
            app.side_is_computer[BLACK] = False
            app.handle_square_click(2, 7)
            app.handle_square_click(2, 4)
            app.handle_square_click(9, 7)
            app.handle_square_click(7, 6)
            app.handle_square_click(2, 4)
            app.handle_square_click(6, 4)
            app.handle_square_click(9, 1)
            app.handle_square_click(7, 2)
            clock[0] = self.FAR_FUTURE_MS / 1000
            app.draw()
            self.assertEqual(
                sound.played,
                ["move", "move", "capture", "move"],
            )
            sound.played.clear()

            clock[0] = 2.0
            app.undo_move()
            clock[0] = self.FAR_FUTURE_MS / 1000
            app.draw()
            self.assertEqual(sound.played, [])

            clock[0] = 3.0
            app.redo_move()
            app.draw()
            self.assertEqual(sound.played, [])
            clock[0] = self.FAR_FUTURE_MS / 1000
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

    def test_switching_sound_style_changes_cue_source(self):
        recorder = RecordingSound()
        app = ChessApp(FakeEngine(), show_window=False, sound=recorder)
        try:
            self.assertEqual(app.sound_style, "classic")
            app._set_sound_style("wood")
            self.assertEqual(app.sound_style, "wood")
            self.assertIs(app.sound, app.sound_styles["wood"])
            app._set_sound_style("classic")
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
