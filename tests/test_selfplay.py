import io
import json
import tempfile
import unittest
from collections import Counter, deque
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from chinese_chess.core.layout import RED
from chinese_chess.openings.game_file import (
    load_openings,
    load_single_opening,
    opening_position,
)
from chinese_chess.core.position import Position, START_FEN
from chinese_chess.core.rules import (
    LONG_CHECK_LOSS,
    NATURAL_LIMIT_DRAW,
    NO_LEGAL_MOVES,
    RuleDecision,
    RuleHistory,
)
from chinese_chess.training.selfplay import (
    BUILTIN_OPENINGS,
    DEFAULT_MAX_PLIES,
    UNRESOLVED,
    SYNTHETIC_MATERIAL_LIMIT_CP,
    SYNTHETIC_SCORE_LIMIT_CP,
    SYNTHETIC_SEARCH_DEPTH,
    EngineConfig,
    GameRecord,
    MoveDecision,
    MoveRecord,
    Player,
    _record_decision,
    _build_parser,
    _developed_major_count,
    _material_score,
    build_game_schedule,
    build_report,
    formal_records,
    generate_synthetic_openings,
    main,
    play_game,
    select_openings,
    summarize,
    summarize_report_data,
)
from chinese_chess.search import SearchResult, search
from rule_cases import RULE_CASES


def fake_cycle_search(
    position,
    depth,
    rule_history=None,
    node_limit=None,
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


class FirstLegalPlayer(Player):
    def choose(self, position, history, depth, node_limit=None):
        move = position.legal_moves()[0]
        return MoveDecision(
            move,
            MoveRecord(
                position.side,
                move.coordinate(),
                depth,
                0,
                1,
                0,
                self.config.identifier,
            ),
        )


class ScriptedPlayer(Player):
    def __init__(self, config, coordinates):
        super().__init__(config)
        self.coordinates = deque(coordinates)

    def choose(self, position, history, depth, node_limit=None):
        coordinate = self.coordinates.popleft()
        move = next(
            move
            for move in position.legal_moves()
            if move.coordinate() == coordinate
        )
        return MoveDecision(
            move,
            MoveRecord(
                position.side,
                coordinate,
                depth,
                0,
                1,
                0,
                self.config.identifier,
            ),
        )


def case_by_name(name):
    return next(case for case in RULE_CASES if case.name == name)


class SelfPlayTests(unittest.TestCase):
    def test_default_global_ply_limit_is_three_hundred(self):
        args = _build_parser().parse_args([])

        self.assertEqual(DEFAULT_MAX_PLIES, 300)
        self.assertEqual(args.max_plies, DEFAULT_MAX_PLIES)

    def test_repetition_game_is_excluded_from_formal_data(self):
        with patch(
            "chinese_chess.training.selfplay.Searcher.search",
            side_effect=fake_cycle_search,
        ):
            record = play_game(depth=1, max_plies=8)

        self.assertEqual(record.reason, "repetition_draw")
        self.assertIsNone(record.winner)
        self.assertEqual(len(record.moves), 8)
        self.assertTrue(record.touched_simplified_rule)
        self.assertFalse(record.formal_data_eligible)

    def test_ply_limit_is_not_treated_as_formal_result(self):
        with patch(
            "chinese_chess.training.selfplay.Searcher.search",
            side_effect=fake_cycle_search,
        ):
            record = play_game(depth=1, max_plies=1)

        self.assertEqual(record.reason, UNRESOLVED)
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
        self.assertFalse(record.touched_simplified_rule)
        self.assertEqual(record.reason, NO_LEGAL_MOVES)
        self.assertIsNotNone(record.winner)

    def test_touched_rule_blocks_formal_eligibility_even_after_normal_loss(self):
        position = RuleHistory.from_fen(
            "3rkr3/9/9/9/9/9/9/9/9/4K4 w - - 0 1"
        ).rebuild_position()
        record = _record_decision(
            position,
            RuleHistory(position),
            RuleDecision(NO_LEGAL_MOVES, position.side),
            touched_simplified_rule=True,
        )

        self.assertFalse(record.formal_data_eligible)

    def test_summary_and_formal_filter_report_exclusion(self):
        records = (
            GameRecord((), None, "repetition_draw", "simplified", False),
            GameRecord((), 0, NO_LEGAL_MOVES, "simplified", True),
            GameRecord((), None, UNRESOLVED, "simplified", False),
        )

        summary = summarize(records)

        self.assertEqual(summary["games"], 3)
        self.assertEqual(summary["formal_data_eligible"], 1)
        self.assertEqual(summary["excluded_from_formal_data"], 2)
        self.assertEqual(summary["results"]["unresolved"], 1)
        self.assertEqual(len(formal_records(records)), 1)

    def test_schedule_reuses_the_same_position_and_swaps_engines(self):
        red = EngineConfig("a")
        black = EngineConfig("b")
        schedule = build_game_schedule(
            4,
            BUILTIN_OPENINGS[:2],
            red,
            black,
        )

        self.assertEqual(schedule[0].red_config, red)
        self.assertEqual(schedule[0].black_config, black)
        self.assertEqual(schedule[1].red_config, black)
        self.assertEqual(schedule[1].black_config, red)
        self.assertEqual(schedule[0].position.side, RED)
        self.assertEqual(
            schedule[0].position.fen(),
            schedule[1].position.fen(),
        )
        self.assertEqual(schedule[0].setup.variant, "standard")
        self.assertEqual(schedule[1].setup.variant, "swapped")
        for scheduled in schedule:
            self.assertTrue(scheduled.position.legal_moves())

    def test_openings_file_loads_fen_and_move_prefixes(self):
        data = {
            "openings": [
                {
                    "name": "central",
                    "fen": START_FEN,
                    "moves": ["h2e2"],
                    "reference": "test reference",
                }
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "openings.json"
            path.write_text(
                json.dumps(data, ensure_ascii=False),
                encoding="utf-8",
            )
            openings = load_openings(path)

        self.assertEqual(len(openings), 1)
        self.assertEqual(openings[0].name, "central")
        self.assertEqual(openings[0].moves, ("h2e2",))
        self.assertEqual(openings[0].source, "file")
        self.assertEqual(openings[0].reference, "test reference")

    def test_real_wxf_opening_set_is_traceable_and_unique(self):
        path = (
            Path(__file__).resolve().parent.parent
            / "data"
            / "openings"
            / "wxf_real"
        )
        openings = load_openings(path)
        final_positions = {
            opening_position(opening).fen() for opening in openings
        }

        self.assertEqual(len(openings), 100)
        self.assertEqual(len(final_positions), 100)
        self.assertEqual(
            Counter(opening.source for opening in openings),
            {"wxf_public_games": 100},
        )
        self.assertEqual(
            Counter(opening.family for opening in openings),
            {
                "central_cannon_vs_screen_horse": 25,
                "central_cannon_other": 10,
                "immortal_guide": 20,
                "flying_elephant": 15,
                "horse_opening": 12,
                "cross_palace_cannon": 9,
                "advisor_corner_cannon": 9,
            },
        )
        for opening in openings:
            self.assertEqual(len(opening.moves), 12)
            self.assertTrue(opening.reference.startswith("WXF-"))

    def test_real_and_synthetic_openings_can_be_combined(self):
        path = (
            Path(__file__).resolve().parent.parent
            / "data"
            / "openings"
            / "wxf_real"
        )

        openings = select_openings(path, 5, 17)

        self.assertEqual(len(openings), 105)
        self.assertEqual(
            Counter(opening.source for opening in openings),
            {
                "wxf_public_games": 100,
                "synthetic_filtered": 5,
            },
        )
        self.assertEqual(
            [opening.source for opening in openings[:10]],
            [
                "wxf_public_games",
                "synthetic_filtered",
                "wxf_public_games",
                "synthetic_filtered",
                "wxf_public_games",
                "synthetic_filtered",
                "wxf_public_games",
                "synthetic_filtered",
                "wxf_public_games",
                "synthetic_filtered",
            ],
        )

    def test_single_opening_loader_rejects_multi_game_files(self):
        path = (
            Path(__file__).resolve().parent.parent
            / "data"
            / "openings"
            / "wxf_real"
            / "wxf_real_001.json"
        )
        opening = load_single_opening(path)
        self.assertEqual(opening.name, "wxf_real_001")

        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "bundle.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            data["openings"].append(
                json.loads(json.dumps(data["openings"][0]))
            )
            data["openings"][1]["name"] = "second"
            bundle.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "单局"):
                load_single_opening(bundle)

    def test_synthetic_openings_are_legal_balanced_and_reproducible(self):
        first = generate_synthetic_openings(12, seed=17)
        second = generate_synthetic_openings(12, seed=17)

        self.assertEqual(first, second)
        final_fens = set()
        for opening in first:
            position = opening_position(opening)
            final_fens.add(position.fen())
            self.assertEqual(opening.source, "synthetic_filtered")
            self.assertIn(len(opening.moves), (8, 9, 10, 11))
            self.assertTrue(position.legal_moves())
            self.assertFalse(position.is_in_check(position.side))
            self.assertLessEqual(
                abs(
                    _material_score(position, RED)
                    - _material_score(position, RED ^ 1)
                ),
                SYNTHETIC_MATERIAL_LIMIT_CP,
            )
            self.assertLessEqual(
                abs(
                    _developed_major_count(position, RED)
                    - _developed_major_count(position, RED ^ 1)
                ),
                1,
            )
            self.assertLessEqual(
                abs(search(position, SYNTHETIC_SEARCH_DEPTH).score),
                SYNTHETIC_SCORE_LIMIT_CP,
            )
        self.assertEqual(len(final_fens), 12)

    def test_different_players_control_their_configured_side(self):
        red = FirstLegalPlayer(EngineConfig("red-engine"))
        black = FirstLegalPlayer(EngineConfig("black-engine"))

        record = play_game(
            depth=1,
            max_plies=2,
            red_player=red,
            black_player=black,
        )

        self.assertEqual(
            [move.engine for move in record.move_records],
            ["red-engine", "black-engine"],
        )
        self.assertEqual(record.red_engine, "red-engine")
        self.assertEqual(record.black_engine, "black-engine")

    def test_fixed_depth_repeats_the_same_game(self):
        first = play_game(depth=1, max_plies=8)
        second = play_game(depth=1, max_plies=8)

        self.assertEqual(first.moves, second.moves)
        self.assertEqual(first.reason, second.reason)

    def test_node_limit_is_forwarded_to_the_search(self):
        with patch(
            "chinese_chess.training.selfplay.Searcher.search",
            side_effect=fake_cycle_search,
        ) as mocked_search:
            play_game(depth=1, max_plies=2, node_limit=25)

        self.assertEqual(mocked_search.call_args.kwargs["node_limit"], 25)

    def test_report_contains_per_move_and_termination_evidence(self):
        record = GameRecord(
            ("h0g2",),
            None,
            UNRESOLVED,
            "simplified",
            False,
            game_id="r1-test-standard",
            opening="test",
            opening_reference="traceable",
            opening_family="test_family",
            variant="standard",
            start_fen="start",
            move_records=(
                MoveRecord(RED, "h0g2", 3, 12, 100, 5, "a"),
            ),
            red_engine="a",
            black_engine="b",
        )

        report = build_report((record,), 3, 300, 500)
        game = report["games"][0]

        self.assertEqual(report["settings"]["nodes_per_move"], 500)
        self.assertEqual(game["termination_reason"], UNRESOLVED)
        self.assertEqual(game["opening_source"], "manual")
        self.assertEqual(game["opening_reference"], "traceable")
        self.assertEqual(game["opening_family"], "test_family")
        self.assertEqual(game["engines"], {"red": "a", "black": "b"})
        self.assertEqual(game["move_records"][0]["nodes"], 100)
        self.assertEqual(game["move_records"][0]["engine"], "a")

    def test_report_summary_reads_existing_per_game_data(self):
        records = (
            GameRecord(
                (),
                RED,
                NO_LEGAL_MOVES,
                "simplified",
                True,
            ),
            GameRecord(
                (),
                RED ^ 1,
                NO_LEGAL_MOVES,
                "simplified",
                True,
            ),
            GameRecord(
                (),
                None,
                "repetition_draw",
                "simplified",
                False,
            ),
            GameRecord(
                (),
                None,
                UNRESOLVED,
                "simplified",
                False,
            ),
        )
        data = build_report(records, 3, 300)
        summary = summarize_report_data(data)

        self.assertEqual(summary["games"], 4)
        self.assertEqual(summary["red_wins"], 1)
        self.assertEqual(summary["black_wins"], 1)
        self.assertEqual(summary["draws"], 1)
        self.assertEqual(summary["unresolved"], 1)
        self.assertEqual(summary["red_win_rate"], 0.25)
        self.assertEqual(summary["draw_rate"], 0.25)
        self.assertEqual(summary["unresolved_rate"], 0.25)
        self.assertEqual(summary["decisive_rate"], 0.5)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            output = io.StringIO()
            with redirect_stdout(output):
                code = main(["--summarize", str(path)])

        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue()), summary)

    def test_scripted_game_ends_on_long_check(self):
        case = case_by_name("single_long_check_on_game_repetition")
        red = ScriptedPlayer(
            EngineConfig("red-script"),
            case.moves[0::2],
        )
        black = ScriptedPlayer(
            EngineConfig("black-script"),
            case.moves[1::2],
        )

        record = play_game(
            depth=1,
            max_plies=20,
            start_position=Position.from_fen(case.fen),
            red_player=red,
            black_player=black,
        )

        self.assertEqual(record.reason, LONG_CHECK_LOSS)
        self.assertEqual(record.responsible_side, RED)
        self.assertTrue(record.touched_simplified_rule)
        self.assertFalse(record.formal_data_eligible)
        self.assertEqual(len(record.moves), 8)

    def test_scripted_game_reaches_natural_limit_without_repetition(self):
        case = case_by_name("synthetic_nonrepeating_natural_limit")
        red = ScriptedPlayer(
            EngineConfig("red-script"),
            case.moves[0::2],
        )
        black = ScriptedPlayer(
            EngineConfig("black-script"),
            case.moves[1::2],
        )

        record = play_game(
            depth=1,
            max_plies=200,
            start_position=Position.from_fen(case.fen),
            red_player=red,
            black_player=black,
        )

        self.assertEqual(record.reason, NATURAL_LIMIT_DRAW)
        self.assertIsNone(record.responsible_side)
        self.assertTrue(record.touched_simplified_rule)
        self.assertFalse(record.formal_data_eligible)
        self.assertEqual(len(record.moves), 120)


if __name__ == "__main__":
    unittest.main()
