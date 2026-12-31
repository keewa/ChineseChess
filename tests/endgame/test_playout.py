import unittest

from chinese_chess.tools.endgame_playout import (
    MAX_PLIES_LIMIT,
    PlayResult,
    _build_parser,
    play_case,
)
from chinese_chess.tools.endgame_suite import ENDGAME_CASES


class EndgamePlayoutTests(unittest.TestCase):
    def test_play_result_passed_follows_expected_outcome(self):
        self.assertTrue(
            PlayResult("a", "red", "red", "no_legal_moves", 3, ()).passed
        )
        self.assertFalse(
            PlayResult("a", "red", "black", "no_legal_moves", 3, ()).passed
        )
        self.assertFalse(
            PlayResult("a", "red", None, "natural_limit_draw", 120, ()).passed
        )
        self.assertTrue(
            PlayResult("a", "draw", None, "repetition_draw", 30, ()).passed
        )
        self.assertFalse(
            PlayResult("a", "draw", "red", "no_legal_moves", 30, ()).passed
        )

    def test_parser_defaults_match_baseline_settings(self):
        args = _build_parser().parse_args([])
        self.assertEqual(args.depth, 8)
        self.assertEqual(args.max_plies, MAX_PLIES_LIMIT)

    def test_play_case_stops_at_ply_limit(self):
        case = next(
            case
            for case in ENDGAME_CASES
            if case.name == "single_high_pawn_vs_single_advisor"
        )
        result = play_case(case, 1, backend="python", max_plies=4)
        self.assertLessEqual(result.plies, 4)
        self.assertGreater(result.plies, 0)
        self.assertIn(result.winner, (None, "red", "black"))
        self.assertTrue(result.reason)


if __name__ == "__main__":
    unittest.main()
