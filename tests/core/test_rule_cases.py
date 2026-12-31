import unittest

from chinese_chess.core.rules import RuleHistory, judge_simplified_rules
from tests.rule_cases import RULE_CASES


class RuleCaseContractTests(unittest.TestCase):
    def test_rule_cases_replay_and_reach_their_declared_repetition(self):
        for case in RULE_CASES:
            with self.subTest(case=case.name):
                history = RuleHistory.from_fen(case.fen, case.moves)
                if case.expected_reason == "natural_limit_draw":
                    self.assertEqual(
                        history.plies_since_capture,
                        120,
                    )
                else:
                    self.assertGreaterEqual(
                        len(history.occurrences()),
                        case.repetition_limit,
                    )
                self.assertNotEqual(case.source, "")

    def test_sourced_cases_receive_the_simplified_decision(self):
        for case in RULE_CASES:
            with self.subTest(case=case.name):
                history = RuleHistory.from_fen(case.fen, case.moves)
                position = history.rebuild_position()

                decision = judge_simplified_rules(
                    position,
                    history,
                    case.repetition_limit,
                )

                self.assertIsNotNone(decision)
                self.assertEqual(decision.reason, case.expected_reason)
                self.assertEqual(decision.loser, case.expected_loser)

    def test_rule_case_names_are_unique(self):
        names = [case.name for case in RULE_CASES]
        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
