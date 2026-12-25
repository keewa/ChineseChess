from __future__ import annotations

import unittest

import pygame

from chinese_chess.study import (
    StudyDataError,
    StudySession,
    load_bundled_study,
    parse_study,
)
from chinese_chess.ui.study_window import StudyApp


class StudySessionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.game = load_bundled_study()

    def test_following_a_branch_and_returning_to_start(self) -> None:
        branch = next(
            node
            for node in self.game.nodes.values()
            if len(node.child_ids) > 1
        )
        session = StudySession(self.game)
        self.assertTrue(session.select(branch.id))
        self.assertTrue(session.next())
        self.assertEqual(session.current_id, branch.child_ids[0])
        self.assertTrue(session.previous())
        self.assertEqual(session.current_id, branch.id)
        self.assertTrue(session.select(branch.child_ids[1]))
        self.assertTrue(session.reset())
        self.assertEqual(session.current_id, self.game.root_id)

    def test_invalid_branch_does_not_become_a_position(self) -> None:
        raw = {
            "schema": 1,
            "id": "bad",
            "title": "损坏样本",
            "edition": {"work": "测试", "version": "一", "note": "测试"},
            "claimed_result": "和",
            "result_source": "测试",
            "initial_fen": "4k4/9/9/9/9/9/9/9/9/4K4 w - - 0 1",
            "nodes": [
                {"id": "root", "parent": None, "move": None},
                {"id": "bad", "parent": "root", "move": "a0a9"},
            ],
        }
        with self.assertRaises(StudyDataError):
            parse_study(raw)


class StudyWindowTest(unittest.TestCase):
    def test_keyboard_moves_through_the_window_and_redraws(self) -> None:
        app = StudyApp(show_window=False)
        try:
            app.draw()
            self.assertTrue(
                app.handle_event(
                    pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT)
                )
                is None
            )
            first_id = app.session.current_id
            self.assertNotEqual(first_id, app.session.game.root_id)
            app.draw()
            app.handle_event(
                pygame.event.Event(pygame.KEYDOWN, key=pygame.K_LEFT)
            )
            self.assertEqual(app.session.current_id, app.session.game.root_id)
            app.draw()
        finally:
            app.shell.close()
            pygame.quit()


if __name__ == "__main__":
    unittest.main()
