import unittest

from chinese_chess.match.diagnostics import SearchTrace, build_diagnostic_report
from chinese_chess.core.layout import BLACK
from chinese_chess.core.notation import ChineseMove
from chinese_chess.core.position import Position, START_FEN


class DiagnosticReportTests(unittest.TestCase):
    def test_report_contains_position_history_settings_and_search_trace(self):
        position = Position.from_fen(START_FEN)
        move = next(
            move for move in position.legal_moves() if move.coordinate() == "e3e4"
        )
        position.push(move)
        trace = SearchTrace((), position.fen(), BLACK, 5)
        trace.info_lines.append(
            "info depth 2 score -12 nodes 345 time 5 pv b7b0 c3c4"
        )
        trace.finish("b7b0")

        report = build_diagnostic_report(
            position,
            ["e3e4"],
            [ChineseMove("兵五进一", 0)],
            red_search_depth=5,
            black_search_depth=3,
            time_limit=1.5,
            traces=[trace],
            rule_set="simplified_anti_repetition_v1",
            rule_reason="long_check_loss",
            rule_loser=0,
        )

        self.assertIn("fen: {}".format(position.fen()), report)
        self.assertIn("position startpos moves e3e4", report)
        self.assertIn("  1. red e3e4 兵五进一", report)
        self.assertIn("  red_max_depth: 5", report)
        self.assertIn("  black_max_depth: 3", report)
        self.assertIn("  move_time_limit_seconds: 1.5", report)
        self.assertIn("    after_moves: 0", report)
        self.assertIn("    root_fen: {}".format(position.fen()), report)
        self.assertIn(
            "    info depth 2 score -12 nodes 345 time 5 pv b7b0 c3c4",
            report,
        )
        self.assertIn("    bestmove: b7b0", report)
        self.assertIn("  set: simplified_anti_repetition_v1", report)
        self.assertIn("  loser: red", report)

    def test_report_marks_an_active_search_and_an_empty_history(self):
        position = Position.from_fen(START_FEN)
        trace = SearchTrace((), position.fen(), BLACK, 4)
        trace.info_lines.append("info depth 1 score 0 nodes 20 time 0 pv e3e4")

        report = build_diagnostic_report(
            position,
            [],
            [],
            red_search_depth=4,
            black_search_depth=4,
            time_limit=0.0,
            traces=[],
            current_trace=trace,
        )

        self.assertIn("position startpos\n", report)
        self.assertIn("moves:\n  none", report)
        self.assertIn("bestmove: <searching>", report)


if __name__ == "__main__":
    unittest.main()
