import unittest

from chinese_chess.tools.endgame_playout import play_case
from chinese_chess.tools.endgame_suite import ENDGAME_CASES

UNRESOLVED_CASES = (
    "three_high_pawns_vs_full_defense",
    "three_high_pawns_vs_full_defense_black",
)


class EndgamePlayoutTests(unittest.TestCase):
    def test_accepted_endgame_cases_pass_at_base_depth(self):
        for case in ENDGAME_CASES:
            if case.name in UNRESOLVED_CASES:
                continue
            with self.subTest(case=case.name):
                result = play_case(case, 8, backend="native")
                self.assertTrue(result.passed, result)


if __name__ == "__main__":
    unittest.main()
