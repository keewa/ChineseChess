import time
import unittest

from chinese_chess.position import START_FEN
from chinese_chess.rules import RULE_CRITICAL_PLIES, RuleHistory
from chinese_chess.search import MATE_SCORE, TT_EXACT, _Search, search
from rule_cases import RULE_CASES


def case_by_name(name):
    return next(case for case in RULE_CASES if case.name == name)


class SearchRuleIntegrationTests(unittest.TestCase):
    def _decision(self, name):
        case = case_by_name(name)
        history = RuleHistory.from_fen(case.fen, case.moves)
        position = history.rebuild_position()
        searcher = _Search(rule_history=history.copy())
        return searcher._rule_result(position, len(history))

    def test_long_check_score_is_relative_to_the_side_to_move(self):
        red_to_move = self._decision("single_long_check_on_search_repetition")
        black_to_move = self._decision(
            "single_long_check_with_opponent_to_move"
        )

        self.assertEqual(red_to_move, (-MATE_SCORE + 6, ()))
        self.assertEqual(black_to_move, (MATE_SCORE - 7, ()))

    def test_mutual_check_and_simplified_repetition_are_draws(self):
        mutual = self._decision("mutual_long_check_on_search_repetition")
        simplified = self._decision(
            "unclassified_chase_is_simplified_repetition_draw"
        )

        self.assertEqual(mutual, (0, ()))
        self.assertEqual(simplified, (0, ()))

    def test_search_does_not_modify_the_callers_game_history(self):
        case = case_by_name(
            "unclassified_chase_is_simplified_repetition_draw"
        )
        history = RuleHistory.from_fen(case.fen, case.moves[:4])
        before = (
            history.entries,
            history.plies_since_capture,
            history.current_key,
        )
        position = history.rebuild_position()

        search(position, 2, rule_history=history)
        search(
            position,
            64,
            deadline=time.perf_counter() - 1,
            rule_history=history,
        )

        self.assertEqual(
            (
                history.entries,
                history.plies_since_capture,
                history.current_key,
            ),
            before,
        )

    def test_root_history_counts_on_the_first_repetition_in_search(self):
        history = RuleHistory.from_fen(
            START_FEN,
            ("h0g2", "h9g7", "g2h0"),
        )
        position = history.rebuild_position()
        move = next(
            move
            for move in position.legal_moves()
            if move.coordinate() == "g7h9"
        )
        captured = position.piece_at(move.to_square)
        position.push(move)
        history.record_move(position, move, captured)
        searcher = _Search(rule_history=history)

        self.assertTrue(history.current_key == history.root_key)
        self.assertEqual(history.occurrence_count(), 2)
        self.assertEqual(
            searcher._rule_result(position, len(history)),
            (0, ()),
        )

    def test_transposition_key_uses_the_position_only(self):
        plain = RuleHistory.from_fen(
            "4k4/9/3R5/9/9/9/9/9/9/5K3 w - - 0 1"
        )
        repeated = RuleHistory.from_fen(
            "4k4/9/3R5/9/9/9/9/9/9/5K3 w - - 0 1",
            ("d7e7", "e9d9", "e7d7", "d9e9"),
        )
        position = plain.rebuild_position()
        self.assertEqual(
            plain.current_key,
            repeated.current_key,
        )

        plain_search = _Search(rule_history=plain)
        repeated_search = _Search(rule_history=repeated)

        self.assertEqual(
            plain_search._table_key(position),
            position.zobrist_hash,
        )
        self.assertEqual(
            plain_search._table_key(position),
            repeated_search._table_key(position),
        )

    def test_critical_capture_age_bypasses_tt_and_null_move(self):
        position = RuleHistory.from_fen(
            "4k4/9/3R5/9/9/9/9/9/9/5K3 w - - 0 1"
        )
        position._capture_age = RULE_CRITICAL_PLIES
        searcher = _Search(rule_history=position)

        self.assertFalse(
            searcher.can_null_move(
                position.rebuild_position(),
                6,
                0,
            )
        )
        searcher.store(
            position.rebuild_position(),
            2,
            10,
            TT_EXACT,
            None,
            1,
        )
        self.assertIsNone(searcher.probe(position.rebuild_position()))

    def test_material_advantage_avoids_an_available_repetition_draw(self):
        fen = (
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/"
            "P1P1P1P1P/1C5C1/4R4/RNBAKABNR w - - 0 1"
        )
        history = RuleHistory.from_fen(
            fen,
            ("h0g2", "h9g7", "g2h0", "g7h9"),
        )
        position = history.rebuild_position()

        result = search(position, 4, rule_history=history)

        self.assertIsNotNone(result.best_move)
        self.assertGreater(result.score, 500)
        self.assertNotEqual(result.best_move.coordinate(), "h0g2")


if __name__ == "__main__":
    unittest.main()
