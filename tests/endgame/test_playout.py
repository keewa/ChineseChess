import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from chinese_chess.core.position import Position
from chinese_chess.endgame import strategy_cards
from chinese_chess.endgame.corpus import load_corpus
from chinese_chess.endgame.playout import (
    MAX_PLIES_LIMIT,
    PlayResult,
    _build_parser,
    main,
    play_case,
)
from chinese_chess.endgame.strategy_card_gen import encode_cards
from chinese_chess.endgame.suite import ENDGAME_CASES
from chinese_chess.paths import ENDGAME_CORPUS_DIR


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
        self.assertEqual(args.threads, 1)
        self.assertEqual(args.evaluator, "baseline")
        self.assertFalse(args.session)
        self.assertFalse(args.json_output)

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

    def test_play_case_can_reuse_one_search_session(self):
        case = next(
            case
            for case in ENDGAME_CASES
            if case.name == "single_high_pawn_vs_single_advisor"
        )
        result = play_case(
            case,
            1,
            backend="python",
            max_plies=4,
            session=True,
        )
        self.assertLessEqual(result.plies, 4)
        self.assertTrue(result.reason)

    def test_cli_filters_corpus_and_uses_candidate_cards(self):
        path = ENDGAME_CORPUS_DIR / "book1-cannon-pawn.json"
        case = next(
            case for case in load_corpus(path).cases if case.number == 90
        )
        position = Position.from_fen(case.initial_fen)
        move = next(
            move
            for move in position.legal_moves()
            if move.coordinate() == case.mainline[0]
        )
        with tempfile.TemporaryDirectory() as temporary:
            cards_path = Path(temporary) / "candidate.xqsc"
            cards_path.write_bytes(
                encode_cards(
                    {
                        (case.initial_fen.split()[0], 0): (
                            strategy_cards.Card(
                                (move.from_square, move.to_square),
                                strategy_cards.WIN,
                            )
                        )
                    }
                )
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = main(
                    [
                        "--corpus",
                        str(path),
                        "--number",
                        "90",
                        "--depth",
                        "1",
                        "--backend",
                        "python",
                        "--max-plies",
                        "1",
                        "--cards",
                        str(cards_path),
                        "--moves",
                        "--json",
                        "--fail-on-failure",
                    ]
                )
        self.assertEqual(status, 1)
        report = json.loads(output.getvalue())
        self.assertEqual(report["summary"]["cases"], 1)
        self.assertEqual(report["summary"]["failed"], 1)
        self.assertEqual(report["results"][0]["corpus_case"], 90)
        self.assertEqual(
            report["results"][0]["moves"],
            [move.coordinate()],
        )


if __name__ == "__main__":
    unittest.main()
