import unittest

from chinese_chess.rules import RuleHistory
from rule_cases import RULE_CASES


class RuleCaseContractTests(unittest.TestCase):
    def test_rule_cases_replay_and_reach_their_declared_repetition(self):
        for case in RULE_CASES:
            with self.subTest(case=case.name):
                history = RuleHistory.from_fen(case.fen, case.moves)
                self.assertGreaterEqual(
                    len(history.occurrences()),
                    case.repetition_limit,
                )
                self.assertNotEqual(case.source, "")

    def test_rule_case_names_are_unique(self):
        names = [case.name for case in RULE_CASES]
        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
