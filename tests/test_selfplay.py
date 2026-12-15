import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from chinese_chess.layout import BLACK, PIECES_PER_SIDE, RED
from chinese_chess.position import START_FEN
from chinese_chess.rules import NO_LEGAL_MOVES, RuleDecision, RuleHistory
from chinese_chess.selfplay import (
    BUILTIN_OPENINGS,
    UNRESOLVED,
    EngineConfig,
    GameRecord,
    MoveDecision,
    MoveRecord,
    Player,
    _record_decision,
    build_game_schedule,
    build_report,
    formal_records,
    load_openings,
    play_game,
    summarize,
)
from chinese_chess.search import SearchResult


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


class SelfPlayTests(unittest.TestCase):
    def test_repetition_game_is_excluded_from_formal_data(self):
        with patch(
            "chinese_chess.selfplay.search",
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
            "chinese_chess.selfplay.search",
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

    def test_schedule_pairs_mirrored_openings_with_swapped_engines(self):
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
        self.assertEqual(schedule[1].position.side, BLACK)
        for scheduled in schedule:
            self.assertTrue(scheduled.position.legal_moves())

    def test_mirrored_position_swaps_colors_and_board(self):
        schedule = build_game_schedule(2)
        standard = schedule[0].position
        mirrored = schedule[1].position

        for piece_type in range(PIECES_PER_SIDE):
            self.assertEqual(
                standard.pieces[RED * PIECES_PER_SIDE + piece_type].bit_count(),
                mirrored.pieces[BLACK * PIECES_PER_SIDE + piece_type].bit_count(),
            )

    def test_openings_file_loads_fen_and_move_prefixes(self):
        data = {
            "openings": [
                {
                    "name": "central",
                    "fen": START_FEN,
                    "moves": ["h2e2"],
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
            "chinese_chess.selfplay.search",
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
        self.assertEqual(game["engines"], {"red": "a", "black": "b"})
        self.assertEqual(game["move_records"][0]["nodes"], 100)
        self.assertEqual(game["move_records"][0]["engine"], "a")


if __name__ == "__main__":
    unittest.main()
