from __future__ import annotations

import contextlib
import io
import unittest

from chinese_chess.__main__ import main


class CommandLineTest(unittest.TestCase):
    def test_top_level_help_lists_user_interfaces(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = main(["--help"])
        self.assertEqual(status, 0)
        self.assertIn("play", output.getvalue())
        self.assertIn("study", output.getvalue())

    def test_unknown_command_reports_failure(self) -> None:
        output = io.StringIO()
        errors = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = main(["不存在的命令"])
        self.assertNotEqual(status, 0)
        self.assertIn("不存在的命令", errors.getvalue())

    def test_study_check_runs_through_command_entry(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = main(["study", "--check"])
        self.assertEqual(status, 0)
        self.assertIn("通过", output.getvalue())


if __name__ == "__main__":
    unittest.main()
