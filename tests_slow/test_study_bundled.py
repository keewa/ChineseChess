from __future__ import annotations

import contextlib
import io
import unittest

from chinese_chess.__main__ import main
from chinese_chess.study import StudyCatalog
from chinese_chess.study.check import check_bundled_studies


class StudyBundledDataTests(unittest.TestCase):
    def test_builtin_catalog_entries_can_be_loaded(self) -> None:
        catalog = StudyCatalog.bundled()
        self.assertTrue(catalog.entries)
        for entry in catalog.entries:
            self.assertEqual(catalog.load(entry.id).title, entry.title)

    def test_bundled_work_ids_resolve_to_work_info(self) -> None:
        catalog = StudyCatalog.bundled()
        for entry in catalog.entries:
            if entry.work_id is None:
                continue
            work = catalog.works.get(entry.work_id)
            self.assertIsNotNone(work, entry.work_id)
            game = catalog.load(entry.id)
            self.assertEqual(game.original_work, work.name)
            self.assertEqual(game.original_author, work.author)
            self.assertEqual(game.publication_era, work.era)
            self.assertEqual(game.publication_year, work.year)

    def test_bundled_studies_pass(self) -> None:
        checks = check_bundled_studies()
        self.assertTrue(checks)
        self.assertTrue(all(check.passed for check in checks))

    def test_study_check_runs_through_command_entry(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = main(["study", "--check"])
        self.assertEqual(status, 0)
        self.assertIn("通过", output.getvalue())


if __name__ == "__main__":
    unittest.main()
