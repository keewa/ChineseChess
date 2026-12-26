from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pygame

from chinese_chess.study import StudyCatalog
from chinese_chess.ui.study_window import StudyApp


def study_data(study_id: str, title: str, moves: tuple[str, ...]) -> dict:
    nodes = [{"id": "root", "parent": None, "move": None}]
    parent = "root"
    for index, move in enumerate(moves, start=1):
        node_id = "m{}".format(index)
        nodes.append({"id": node_id, "parent": parent, "move": move})
        parent = node_id
    return {
        "schema": 1,
        "id": study_id,
        "title": title,
        "claimed_result": "和",
        "result_source": "测试底本",
        "initial_fen": "3k5/9/9/9/9/9/9/9/9/4K4 w - - 0 1",
        "edition": {"work": "测试谱", "version": "一", "note": "测试底本"},
        "nodes": nodes,
    }


def write_study(directory: Path, study_id: str, title: str, moves: tuple[str, ...]) -> Path:
    path = directory / (study_id + ".json")
    path.write_text(
        json.dumps(study_data(study_id, title, moves), ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def key_event(key: int) -> pygame.event.Event:
    return pygame.event.Event(pygame.KEYDOWN, key=key, mod=0)


class StudyCatalogTest(unittest.TestCase):
    def test_catalog_lists_readable_studies_and_ignores_damaged_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_study(directory, "first", "第一局", ("e0f0",))
            write_study(directory, "second", "第二局", ("e0f0",))
            (directory / "broken.json").write_text("{", encoding="utf-8")

            catalog = StudyCatalog.from_directory(directory)
            self.assertEqual(
                [entry.title for entry in catalog.entries],
                ["第一局", "第二局"],
            )
            self.assertEqual(catalog.load("second").title, "第二局")

    def test_builtin_catalog_entries_can_be_loaded(self) -> None:
        catalog = StudyCatalog.bundled()
        self.assertTrue(catalog.entries)
        for entry in catalog.entries:
            self.assertEqual(catalog.load(entry.id).title, entry.title)


class StudySelectionTest(unittest.TestCase):
    def test_selecting_another_study_starts_it_from_its_initial_position(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_study(directory, "first", "第一局", ("e0f0", "d9e9"))
            write_study(directory, "second", "第二局", ("e0f0",))
            app = StudyApp(
                show_window=False,
                catalog=StudyCatalog.from_directory(directory),
            )
            try:
                app.draw()
                app.handle_event(key_event(pygame.K_RIGHT))
                position = app.session.state().position
                tree_moves = {
                    (
                        app.session.game.nodes[child].move.from_square,
                        app.session.game.nodes[child].move.to_square,
                    )
                    for child in app.session.state().current.child_ids
                }
                free_move = next(
                    move
                    for move in position.legal_moves()
                    if (move.from_square, move.to_square) not in tree_moves
                )
                app.session.play_move(free_move.from_square, free_move.to_square)
                self.assertTrue(app.session.is_deviated)

                app.handle_event(key_event(pygame.K_TAB))
                app.handle_event(key_event(pygame.K_DOWN))
                app.handle_event(key_event(pygame.K_RETURN))
                app.draw()

                self.assertEqual(app.session.game.title, "第二局")
                self.assertEqual(
                    app.session.current_id,
                    app.session.game.root_id,
                )
                self.assertFalse(app.session.is_deviated)
            finally:
                app.shell.close()
                pygame.quit()

    def test_failed_selection_keeps_current_study_and_position(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_study(directory, "first", "第一局", ("e0f0", "d9e9"))
            second = write_study(directory, "second", "第二局", ("e0f0",))
            app = StudyApp(
                show_window=False,
                catalog=StudyCatalog.from_directory(directory),
            )
            try:
                app.draw()
                app.handle_event(key_event(pygame.K_RIGHT))
                current_id = app.session.current_id
                position = app.session.state().position
                tree_moves = {
                    (
                        app.session.game.nodes[child].move.from_square,
                        app.session.game.nodes[child].move.to_square,
                    )
                    for child in app.session.state().current.child_ids
                }
                free_move = next(
                    move
                    for move in position.legal_moves()
                    if (move.from_square, move.to_square) not in tree_moves
                )
                app.session.play_move(free_move.from_square, free_move.to_square)
                position_before = app.session.state().position.fen()
                second.write_text("{", encoding="utf-8")

                app.handle_event(key_event(pygame.K_TAB))
                app.handle_event(key_event(pygame.K_DOWN))
                app.handle_event(key_event(pygame.K_RETURN))
                app.draw()

                self.assertEqual(app.session.game.title, "第一局")
                self.assertEqual(app.session.current_id, current_id)
                self.assertTrue(app.session.is_deviated)
                self.assertEqual(
                    app.session.state().position.fen(),
                    position_before,
                )
                app.handle_event(
                    pygame.event.Event(
                        pygame.KEYDOWN,
                        key=pygame.K_z,
                        mod=pygame.KMOD_CTRL,
                    )
                )
                app.handle_event(key_event(pygame.K_RIGHT))
                self.assertNotEqual(app.session.current_id, current_id)
            finally:
                app.shell.close()
                pygame.quit()


if __name__ == "__main__":
    unittest.main()
