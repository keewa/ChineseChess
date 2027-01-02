import time
import unittest

from chinese_chess.core.position import Position, START_FEN
from chinese_chess.core.rules import (
    NATURAL_LIMIT_PLIES,
    RuleHistory,
    has_closed_long_check_cycle,
    latest_closed_long_check_loser,
)
from chinese_chess.search import MATE_SCORE, search
from chinese_chess.search.python_backend import _Search
from tests.rule_cases import RULE_CASES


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

        self.assertEqual(red_to_move, (-MATE_SCORE + 8, ()))
        self.assertEqual(black_to_move, (MATE_SCORE - 11, ()))

    def test_mutual_check_and_simplified_repetition_are_draws(self):
        mutual = self._decision("mutual_long_check_on_search_repetition")
        simplified = self._decision(
            "unclassified_chase_is_simplified_repetition_draw"
        )

        self.assertEqual(mutual, (0, ()))
        self.assertEqual(simplified, (0, ()))

    def test_same_piece_attack_ignores_exchange_value(self):
        chase = self._decision("synthetic_single_long_chase_same_piece")
        rook_attack = self._decision(
            "synthetic_equal_rook_attack_is_long_chase"
        )

        self.assertEqual(chase, (-MATE_SCORE + 8, ()))
        self.assertEqual(rook_attack, (-MATE_SCORE + 8, ()))

    def test_same_piece_attack_ignores_target_protection(self):
        unprotected = self._decision(
            "reported_unprotected_cannon_same_piece_long_chase"
        )
        protected = self._decision(
            "protected_cannon_same_piece_long_chase"
        )

        self.assertEqual(unprotected, (MATE_SCORE - 8, ()))
        self.assertEqual(protected, (MATE_SCORE - 8, ()))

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

    def test_a_second_occurrence_does_not_decide_the_game(self):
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
        self.assertIsNone(
            searcher._rule_result(position, len(history))
        )

        cycle = ("h0g2", "h9g7", "g2h0", "g7h9")
        complete_history = RuleHistory.from_fen(
            START_FEN,
            cycle * 2,
        )
        complete_position = complete_history.rebuild_position()
        complete_searcher = _Search(rule_history=complete_history)
        self.assertEqual(complete_history.occurrence_count(), 3)
        self.assertEqual(
            complete_searcher._rule_result(
                complete_position,
                len(complete_history),
            ),
            (0, ()),
        )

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

    def test_natural_limit_can_be_disabled_for_study_positions(self):
        fen = "5k3/9/9/9/9/9/9/9/9/R4K3 w - - 0 1"
        for backend in ("native", "python"):
            history = RuleHistory(Position.from_fen(fen))
            history._capture_age = NATURAL_LIMIT_PLIES
            position = history.rebuild_position()

            enabled = search(
                position,
                3,
                backend=backend,
                rule_history=history,
            )
            disabled = search(
                position,
                3,
                backend=backend,
                rule_history=history,
                natural_limit_enabled=False,
            )

            self.assertEqual(enabled.score, 0)
            self.assertGreater(disabled.score, 0)

    def test_repetition_history_does_not_change_raw_search_score(self):
        fen = "4k4/5a3/3R5/9/9/9/9/9/9/5K3 w - - 0 1"
        cycle = ("d7a7", "e9d9", "a7d7")
        repeat_history = RuleHistory.from_fen(fen, cycle)
        position = repeat_history.rebuild_position()
        control_history = RuleHistory.from_fen(position.fen())
        for backend in ("native", "python"):
            control = search(
                position,
                1,
                backend=backend,
                rule_history=control_history,
                use_strategy_cards=False,
            )
            repeated = search(
                position,
                1,
                backend=backend,
                rule_history=repeat_history,
                use_strategy_cards=False,
            )

            self.assertEqual(control.best_move.coordinate(), "d9e9")
            self.assertEqual(repeated.best_move.coordinate(), "d9e9")
            self.assertEqual(repeated.score, control.score)

    def test_real_draws_still_score_zero(self):
        fen = "4k4/5a3/3R5/9/9/9/9/9/9/5K3 w - - 0 1"
        cycle = ("d7a7", "e9d9", "a7d7")
        third_history = RuleHistory.from_fen(
            fen,
            cycle + ("d9e9",) + cycle,
        )
        natural_history = RuleHistory.from_fen(fen, cycle)
        natural_history._capture_age = NATURAL_LIMIT_PLIES - 2
        for backend in ("native", "python"):
            third = search(
                third_history.rebuild_position(),
                1,
                backend=backend,
                rule_history=third_history,
                use_strategy_cards=False,
            )
            natural = search(
                natural_history.rebuild_position(),
                2,
                backend=backend,
                rule_history=natural_history,
                use_strategy_cards=False,
            )

            self.assertEqual(third.score, 0)
            self.assertEqual(natural.score, 0)

    def test_closed_long_check_cycle_identifies_the_checking_side(self):
        fen = "c2a1k3/2c1a2R1/b6P1/8p/9/9/9/9/4K4/9 w - - 0 1"
        cycle = ("h8h9", "f9f8", "h9h8", "f8f9")
        history = RuleHistory.from_fen(fen, cycle)
        self.assertEqual(latest_closed_long_check_loser(history), 0)

    def test_closed_quiet_cycle_is_not_treated_as_long_check(self):
        history = RuleHistory.from_fen(
            START_FEN,
            ("h0g2", "h9g7", "g2h0", "g7h9"),
        )
        self.assertIsNone(latest_closed_long_check_loser(history))

    def test_unclosed_future_check_cycle_keeps_raw_search_choice(self):
        position = Position.from_fen(
            "c2a1k3/2c1a2R1/b6P1/8p/9/9/9/9/4K4/9 w - - 0 1"
        )
        history = RuleHistory(position)
        self.assertFalse(has_closed_long_check_cycle(history))
        for backend in ("native", "python"):
            raw = search(
                position,
                4,
                backend=backend,
                rule_history=history,
                use_strategy_cards=False,
            )
            guarded = search(
                position,
                4,
                backend=backend,
                rule_history=history,
                use_strategy_cards=False,
                avoid_repetition=True,
            )
            self.assertEqual(guarded.best_move, raw.best_move)
            self.assertEqual(guarded.score, raw.score)

    def test_strict_check_repetition_ends_subsequent_closed_cycles(self):
        fen = "c2a1k3/2c1a2R1/b6P1/8p/9/9/9/9/4K4/9 w - - 0 1"
        check_cycle = ("h8h9", "f9f8", "h9h8", "f8f9")
        history = RuleHistory.from_fen(fen, check_cycle)
        self.assertTrue(has_closed_long_check_cycle(history))
        position = history.rebuild_position()
        searcher = _Search(
            rule_history=history.copy(),
            strict_check_repetitions=True,
        )
        self.assertEqual(
            searcher._rule_result(position, len(history)),
            (-MATE_SCORE + len(history), ()),
        )


if __name__ == "__main__":
    unittest.main()
