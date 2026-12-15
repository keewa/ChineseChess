import unittest
from unittest.mock import patch

from chinese_chess.rules import NO_LEGAL_MOVES, RuleDecision, RuleHistory
from chinese_chess.selfplay import (
    GameRecord,
    _record_decision,
    formal_records,
    play_game,
    summarize,
)
from chinese_chess.search import SearchResult


def fake_cycle_search(
    position,
    depth,
    rule_history=None,
    **kwargs,
):
    coordinates = ("h0g2", "h9g7", "g2h0", "g7h9")
    coordinate = coordinates[len(rule_history) % len(coordinates)]
    move = next(
        move
        for move in position.legal_moves()
        if move.coordinate() == coordinate
    )
    return SearchResult(move, 0, depth, 1, (move,), ())


class SelfPlayTests(unittest.TestCase):
    def test_repetition_game_is_excluded_from_formal_data(self):
        with patch(
            "chinese_chess.selfplay.search",
            side_effect=fake_cycle_search,
        ):
            record = play_game(depth=1, max_plies=8)

        self.assertEqual(record.reason, "repetition_draw")
        self.assertIsNone(record.winner)
        self.assertEqual(len(record.moves), 8)
        self.assertFalse(record.formal_data_eligible)

    def test_ply_limit_is_not_treated_as_formal_result(self):
        with patch(
            "chinese_chess.selfplay.search",
            side_effect=fake_cycle_search,
        ):
            record = play_game(depth=1, max_plies=1)

        self.assertEqual(record.reason, "ply_limit")
        self.assertFalse(record.formal_data_eligible)

    def test_no_legal_moves_is_a_formal_loss(self):
        position = RuleHistory.from_fen(
            "3rkr3/9/9/9/9/9/9/9/9/4K4 w - - 0 1"
        ).rebuild_position()
        history = RuleHistory(position)

        record = _record_decision(
            position,
            history,
            RuleDecision(NO_LEGAL_MOVES, position.side),
        )

        self.assertTrue(record.formal_data_eligible)
        self.assertEqual(record.reason, NO_LEGAL_MOVES)
        self.assertIsNotNone(record.winner)

    def test_summary_and_formal_filter_report_exclusion(self):
        records = (
            GameRecord((), None, "repetition_draw", "simplified", False),
            GameRecord((), 0, NO_LEGAL_MOVES, "simplified", True),
            GameRecord((), None, "ply_limit", "simplified", False),
        )

        summary = summarize(records)

        self.assertEqual(summary["games"], 3)
        self.assertEqual(summary["formal_data_eligible"], 1)
        self.assertEqual(summary["excluded_from_formal_data"], 2)
        self.assertEqual(len(formal_records(records)), 1)


if __name__ == "__main__":
    unittest.main()
