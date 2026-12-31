import unittest

from chinese_chess.tools.endgame_playout import play_case
from chinese_chess.tools.endgame_suite import ENDGAME_CASES

UNRESOLVED_CASES = (
    "three_high_pawns_vs_full_defense",
    "three_high_pawns_vs_full_defense_black",
)


class EndgamePlayoutTests(unittest.TestCase):
    def _verify(self, prefix):
        for case in ENDGAME_CASES:
            if case.name in UNRESOLVED_CASES:
                continue
            if prefix and not case.name.startswith(prefix):
                continue
            with self.subTest(case=case.name):
                result = play_case(case, 8, backend="native")
                self.assertTrue(result.passed, result)

    def test_rook_cases(self):
        self._verify("rook_")

    def test_single_pawn_cases(self):
        self._verify("single_")

    def test_two_pawn_cases(self):
        self._verify("two_")

    def test_other_cases(self):
        for case in ENDGAME_CASES:
            if case.name in UNRESOLVED_CASES:
                continue
            if case.name.startswith(("rook_", "single_", "two_")):
                continue
            with self.subTest(case=case.name):
                result = play_case(case, 8, backend="native")
                self.assertTrue(result.passed, result)


if __name__ == "__main__":
    unittest.main()
