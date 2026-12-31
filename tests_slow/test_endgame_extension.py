import unittest

from chinese_chess.tools.endgame_playout import play_case
from chinese_chess.tools.endgame_suite import ENDGAME_CASES

SMALL_ENDGAME_CASES = (
    "single_pawn_with_advisor_vs_single_advisor",
    "single_pawn_with_advisor_vs_single_advisor_black",
    "single_pawn_with_advisor_tactical_win_vs_single_advisor",
    "single_pawn_with_advisor_tactical_win_vs_single_advisor_black",
    "single_pawn_with_elephant_vs_single_advisor",
    "single_pawn_with_elephant_vs_single_advisor_black",
    "single_pawn_with_elephant_tactical_win_vs_single_advisor",
    "single_pawn_with_elephant_tactical_win_vs_single_advisor_black",
)


class EndgameExtensionTests(unittest.TestCase):
    def test_small_endgame_cases_pass_at_base_depth(self):
        for name in SMALL_ENDGAME_CASES:
            case = next(case for case in ENDGAME_CASES if case.name == name)
            with self.subTest(case=name):
                result = play_case(case, 8, backend="native")
                self.assertTrue(result.passed, result)


if __name__ == "__main__":
    unittest.main()
