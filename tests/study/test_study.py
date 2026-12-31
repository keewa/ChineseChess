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

    def test_tree_move_follows_book_and_other_move_deviates(self) -> None:
        session = StudySession(self.game)
        root = self.game.nodes[self.game.root_id]
        book_node = self.game.nodes[root.child_ids[0]]
        self.assertIsNotNone(book_node.move)
        followed = session.play_move(
            book_node.move.from_square,
            book_node.move.to_square,
        )
        self.assertIsNotNone(followed)
        self.assertTrue(followed.followed_tree)
        self.assertFalse(session.state().is_deviated)
        self.assertEqual(session.current_id, book_node.id)

        session.reset()
        position = session.state().position
        tree_moves = {
            (self.game.nodes[child].move.from_square, self.game.nodes[child].move.to_square)
            for child in root.child_ids
            if self.game.nodes[child].move is not None
        }
        free_move = next(
            move
            for move in position.legal_moves()
            if (move.from_square, move.to_square) not in tree_moves
        )
        result = session.play_move(free_move.from_square, free_move.to_square)
        self.assertIsNotNone(result)
        self.assertFalse(result.followed_tree)
        self.assertTrue(session.state().is_deviated)
        self.assertEqual(session.state().free_move_count, 1)
        self.assertEqual(session.current_id, self.game.root_id)
        self.assertTrue(session.return_to_line())
        self.assertFalse(session.state().is_deviated)

    def test_undo_removes_only_free_moves(self) -> None:
        session = StudySession(self.game)
        root = self.game.nodes[self.game.root_id]
        tree_moves = {
            (self.game.nodes[child].move.from_square, self.game.nodes[child].move.to_square)
            for child in root.child_ids
            if self.game.nodes[child].move is not None
        }
        first = next(
            move
            for move in session.state().position.legal_moves()
            if (move.from_square, move.to_square) not in tree_moves
        )
        session.play_move(first.from_square, first.to_square)
        self.assertTrue(session.state().is_deviated)
        position = session.state().position
        second = position.legal_moves()[0]
        session.play_move(second.from_square, second.to_square)
        self.assertEqual(session.state().free_move_count, 2)
        self.assertTrue(session.undo_free())
        self.assertEqual(session.state().free_move_count, 1)
        self.assertTrue(session.state().is_deviated)
        self.assertTrue(session.state().can_redo)
        self.assertTrue(session.redo_free())
        self.assertEqual(session.state().free_move_count, 2)
        self.assertFalse(session.state().can_redo)
        self.assertTrue(session.undo_free())
        self.assertTrue(session.undo_free())
        self.assertFalse(session.state().is_deviated)
        self.assertTrue(session.state().can_redo)
        self.assertTrue(session.redo_free())
        self.assertEqual(session.state().free_move_count, 1)
        self.assertTrue(session.return_to_line())
        self.assertFalse(session.state().can_redo)

    def test_rule_history_follows_the_selected_line_and_free_moves(self) -> None:
        session = StudySession(self.game)
        root = session.state()
        self.assertEqual(len(root.rule_history), 0)
        self.assertEqual(
            root.rule_history.current_key,
            root.rule_history.root_key,
        )

        first_id = self.game.nodes[self.game.root_id].child_ids[0]
        first = self.game.nodes[first_id].move
        self.assertIsNotNone(first)
        session.play_move(first.from_square, first.to_square)
        on_line = session.state()
        self.assertEqual(len(on_line.rule_history), 1)
        self.assertEqual(
            on_line.rule_history.current_key,
            on_line.rule_history.current_key.from_position(
                on_line.position
            ),
        )

        self.assertTrue(session.reset())
        root_position = session.state().position
        tree_moves = {
            self.game.nodes[child].move
            for child in self.game.nodes[self.game.root_id].child_ids
        }
        free_move = next(
            move
            for move in root_position.legal_moves()
            if move not in tree_moves
        )
        session.play_move(free_move.from_square, free_move.to_square)
        self.assertEqual(len(session.state().rule_history), 1)
        self.assertTrue(session.undo_free())
        self.assertEqual(len(session.state().rule_history), 0)
        self.assertTrue(session.redo_free())
        self.assertEqual(len(session.state().rule_history), 1)

    def test_entire_main_line_plays_without_rule_adjudication(self) -> None:
        session = StudySession(self.game)
        visited = [session.current_id]
        while session.state().can_next:
            child_id = self.game.nodes[session.current_id].child_ids[0]
            move = self.game.nodes[child_id].move
            self.assertIsNotNone(move)
            result = session.play_move(move.from_square, move.to_square)
            self.assertIsNotNone(result)
            self.assertTrue(result.followed_tree)
            visited.append(session.current_id)
        self.assertEqual(len(visited), len(set(visited)))
        self.assertFalse(session.state().is_deviated)

    def test_manual_play_alternates_between_both_sides(self) -> None:
        session = StudySession(self.game)
        red_move = session.state().position.legal_moves()[0]
        self.assertTrue(session.legal_targets(red_move.from_square))
        self.assertIsNotNone(
            session.play_move(red_move.from_square, red_move.to_square)
        )
        black_move = session.state().position.legal_moves()[0]
        self.assertTrue(session.legal_targets(black_move.from_square))
        self.assertIsNotNone(
            session.play_move(black_move.from_square, black_move.to_square)
        )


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
