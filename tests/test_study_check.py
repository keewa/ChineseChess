from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from chinese_chess.study.check import check_bundled_studies, check_study_paths
from chinese_chess.study_check import main


def valid_study() -> dict:
    return {
        "schema": 1,
        "id": "sample",
        "title": "样本",
        "claimed_result": "和",
        "result_source": "测试底本",
        "initial_fen": "3k5/9/9/9/9/9/9/9/9/4K4 w - - 0 1",
        "edition": {"work": "测试谱", "version": "一", "note": "测试底本"},
        "nodes": [
            {"id": "root", "parent": None, "move": None},
            {"id": "m1", "parent": "root", "move": "e0f0"},
        ],
    }


class StudyCheckTest(unittest.TestCase):
    def test_bundled_studies_pass(self) -> None:
        checks = check_bundled_studies()
        self.assertTrue(checks)
        self.assertTrue(all(check.passed for check in checks))

    def test_batch_continues_after_bad_files_and_reports_each(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            good = directory / "good.json"
            illegal = directory / "illegal.json"
            broken = directory / "broken.json"
            good.write_text(
                json.dumps(valid_study(), ensure_ascii=False),
                encoding="utf-8",
            )
            bad_study = valid_study()
            bad_study["nodes"][1]["move"] = "a0a9"
            illegal.write_text(
                json.dumps(bad_study, ensure_ascii=False),
                encoding="utf-8",
            )
            broken.write_text("{", encoding="utf-8")

            results = {
                Path(check.source).name: check
                for check in check_study_paths([directory])
            }
            self.assertEqual(
                set(results),
                {"good.json", "illegal.json", "broken.json"},
            )
            self.assertTrue(results["good.json"].passed)
            self.assertFalse(results["illegal.json"].passed)
            self.assertFalse(results["broken.json"].passed)

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = main([str(directory)])
            self.assertNotEqual(status, 0)
            for name in results:
                self.assertIn(name, output.getvalue())

    def test_valid_input_passes_from_command_line(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "good.json"
            path.write_text(
                json.dumps(valid_study(), ensure_ascii=False),
                encoding="utf-8",
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = main([str(path)])
            self.assertEqual(status, 0)


if __name__ == "__main__":
    unittest.main()
