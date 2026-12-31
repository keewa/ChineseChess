from __future__ import annotations

import unittest

import pygame

from chinese_chess.core.position import Position
from chinese_chess.ui.board import MOVE_ANIMATION_MS, BoardPicture
from chinese_chess.ui.study_window import StudyApp


class BoardAnimationQueueTest(unittest.TestCase):
    def test_forward_steps_queue_sounds_and_backward_steps_are_silent(self) -> None:
        app = StudyApp(show_window=False)
        try:
            game = app.session.game
            root = app.session.state().position
            first = game.nodes[game.nodes[game.root_id].child_ids[0]]
            second = game.nodes[first.child_ids[0]]
            assert first.move is not None
            assert second.move is not None
            after_first = Position.from_fen(first.fen)
            after_second = Position.from_fen(second.fen)
            board = app.board

            board.present(
                BoardPicture(after_second, None, (), None, False)
            )
            board.enqueue_move(first.move, root, True, 0)
            board.enqueue_move(second.move, after_first, True, 0)
            self.assertEqual(board.draw(0), ())
            self.assertEqual(len(board.draw(MOVE_ANIMATION_MS)), 1)
            self.assertEqual(len(board.draw(MOVE_ANIMATION_MS * 2)), 1)

            board.present(BoardPicture(root, None, (), None, False))
            board.enqueue_move(first.move, root, False, 0)
            self.assertEqual(board.draw(0), ())
            self.assertEqual(board.draw(MOVE_ANIMATION_MS), ())
        finally:
            app.shell.close()
            pygame.quit()


if __name__ == "__main__":
    unittest.main()
