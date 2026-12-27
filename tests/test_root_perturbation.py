import io
import json
import unittest

from chinese_chess.openings.game_file import Opening
from chinese_chess.core.position import Position, START_FEN
from chinese_chess.training.resumable_selfplay import _packet_for_record
from chinese_chess.search.root_perturbation import (
    ROOT_PERTURBATION_CANDIDATES,
    ROOT_PERTURBATION_DEPTH,
    ROOT_PERTURBATION_MARGIN_CP,
    ROOT_PERTURBATION_WINDOW_PLIES,
    RootPerturbationAudit,
    RootPerturbationConfig,
    RootPerturbationEvent,
    choose_root_candidate,
    should_trigger,
)
from chinese_chess.core.rules import RULESET_SIMPLIFIED, RuleHistory
from chinese_chess.search import MATE_SCORE
from chinese_chess.training.selfplay import (
    GameRecord,
    _build_parser,
    build_report,
    play_game,
    training_metadata,
)
from chinese_chess.match.ucci import UcciEngine


class RootPerturbationTests(unittest.TestCase):
    def setUp(self):
        self.position = Position.from_fen(START_FEN)
        self.history = RuleHistory(self.position)
        self.moves = tuple(self.position.legal_moves())
        self.best = self.moves[0]

    def _config(self, **overrides):
        values = {
            "enabled": True,
            "seed": 17,
            "score_margin_cp": ROOT_PERTURBATION_MARGIN_CP,
            "candidate_limit": ROOT_PERTURBATION_CANDIDATES,
            "start_ply": 1,
            "end_ply": ROOT_PERTURBATION_WINDOW_PLIES,
        }
        values.update(overrides)
        return RootPerturbationConfig(**values)

    def test_disabled_and_untriggered_do_not_score(self):
        calls = []

        def score_moves(position, history, moves, depth):
            calls.append((tuple(moves), depth))
            return {move: 0 for move in moves}

        disabled, event = choose_root_candidate(
            RootPerturbationConfig(enabled=False),
            17,
            self.position,
            self.history,
            self.best,
            0,
            8,
            score_moves,
        )
        untriggered, event2 = choose_root_candidate(
            self._config(start_ply=2, end_ply=2),
            17,
            self.position,
            self.history,
            self.best,
            0,
            8,
            score_moves,
        )

        self.assertEqual(disabled, self.best)
        self.assertEqual(untriggered, self.best)
        self.assertIsNone(event)
        self.assertIsNone(event2)
        self.assertEqual(calls, [])

    def test_unified_candidates_follow_config_constraints(self):
        config = self._config()
        history = RuleHistory.from_fen(
            START_FEN,
            ("h0g2", "h9g7"),
        )
        middle = history.rebuild_position()
        middle_best = middle.legal_moves()[0]
        cases = (
            (self.position, self.history, self.best, 7, 10),
            (middle, history, middle_best, 0, 8),
        )
        events = []
        depths = []

        for position, position_history, best, search_score, completed in cases:
            calls = []
            legal = tuple(position.legal_moves())

            def score_moves(position, history, moves, depth):
                calls.append((tuple(moves), depth))
                return {
                    move: 30 if move == best else 10
                    for move in moves
                }

            selected, event = choose_root_candidate(
                config,
                17,
                position,
                position_history,
                best,
                search_score,
                completed,
                score_moves,
            )

            self.assertIn(selected, legal)
            self.assertIsNotNone(event)
            self.assertEqual(len(calls), 1)
            self.assertEqual(set(calls[0][0]), set(legal))
            self.assertGreaterEqual(calls[0][1], 1)
            self.assertLessEqual(calls[0][1], completed)
            self.assertLessEqual(calls[0][1], ROOT_PERTURBATION_DEPTH)
            self.assertEqual(event.candidate_depth, calls[0][1])
            self.assertEqual(event.candidate_limit, config.candidate_limit)
            self.assertEqual(event.margin_cp, config.score_margin_cp)
            self.assertEqual(event.best_move, best.coordinate())
            self.assertEqual(event.anchor_score, 30)
            self.assertEqual(event.search_score, search_score)
            self.assertGreaterEqual(event.candidate_count, 1)
            self.assertLessEqual(
                event.candidate_count,
                min(config.candidate_limit, len(legal)),
            )
            self.assertIn(
                best.coordinate(),
                {item[0] for item in event.candidates},
            )
            self.assertIn(
                selected.coordinate(),
                {item[0] for item in event.candidates},
            )
            self.assertTrue(
                all(item[2] <= config.score_margin_cp for item in event.candidates)
            )
            depths.append(calls[0][1])
            events.append(event)

        self.assertEqual(depths[0], depths[1])
        self.assertEqual(events[0].margin_cp, events[1].margin_cp)
        self.assertEqual(events[0].candidate_limit, events[1].candidate_limit)

    def test_actual_depth_caps_candidate_depth(self):
        calls = []

        def score_moves(position, history, moves, depth):
            calls.append(depth)
            return {
                move: 100 if move == self.best else 95
                for move in moves
            }

        selected, event = choose_root_candidate(
            self._config(),
            17,
            self.position,
            self.history,
            self.best,
            0,
            4,
            score_moves,
        )

        self.assertIn(selected, self.moves)
        self.assertEqual(len(calls), 1)
        self.assertGreaterEqual(calls[0], 1)
        self.assertLessEqual(calls[0], 4)
        self.assertLessEqual(calls[0], ROOT_PERTURBATION_DEPTH)
        self.assertEqual(event.candidate_depth, calls[0])
        self.assertLessEqual(event.candidate_count, event.candidate_limit)
        self.assertIn(self.best.coordinate(), {
            item[0] for item in event.candidates
        })

    def test_check_and_mate_use_only_legal_scores_without_special_cases(self):
        calls = []
        check_position = Position.from_fen(
            "rnbakabnr/9/7c1/p1p1p1p1p/9/9/"
            "P1P1P1P1P/1C5C1/4A4/RcB1KABNR w - - 0 2"
        )
        check_history = RuleHistory(check_position)
        best = check_position.legal_moves()[0]

        selected, event = choose_root_candidate(
            self._config(),
            17,
            check_position,
            check_history,
            best,
            0,
            4,
            lambda position, history, moves, depth: calls.append(
                (moves, depth)
            ) or {
                move: 100 if move == best else 95
                for move in moves
            },
        )
        mate_selected, mate_event = choose_root_candidate(
            self._config(),
            17,
            self.position,
            self.history,
            self.best,
            MATE_SCORE - 1,
            4,
            lambda position, history, moves, depth: calls.append(
                (moves, depth)
            ) or {
                move: 100 if move == self.best else 95
                for move in moves
            },
        )

        self.assertIn(selected, check_position.legal_moves())
        self.assertIn(mate_selected, self.position.legal_moves())
        self.assertIsNotNone(event)
        self.assertIsNotNone(mate_event)
        self.assertEqual(len(calls), 2)

    def test_should_trigger_uses_only_the_active_window(self):
        config = self._config()
        self.assertTrue(
            should_trigger(
                config,
                17,
                self.position,
                self.history,
                self.best,
                0,
                8,
            )
        )
        payload = config.as_dict()
        self.assertNotIn("max_triggers", payload)
        self.assertNotIn("probability", payload)
        self.assertNotIn("shallow_depth", payload)
        self.assertFalse(
            should_trigger(
                self._config(start_ply=2, end_ply=2),
                17,
                self.position,
                self.history,
                self.best,
                0,
                8,
            )
        )

    def test_selfplay_uses_existing_search_player_and_records_audit(self):
        plain = play_game(depth=1, max_plies=2)
        disabled = play_game(
            depth=1,
            max_plies=2,
            root_perturbation=RootPerturbationConfig(enabled=False),
        )
        perturbed = play_game(
            depth=1,
            max_plies=2,
            root_perturbation=self._config(
                score_margin_cp=1000,
            ),
        )

        self.assertEqual(plain.moves, disabled.moves)
        self.assertNotIn("root_perturbation", disabled.as_dict())
        self.assertIsNotNone(perturbed.root_perturbation)
        self.assertEqual(perturbed.root_perturbation.trigger_count, 2)
        self.assertEqual(len(perturbed.moves), 2)
        self.assertIn(
            perturbed.moves[0],
            {
                move.coordinate()
                for move in Position.from_fen(START_FEN).legal_moves()
            },
        )

    def test_report_metadata_and_resumable_packet_include_audit(self):
        event = RootPerturbationEvent(
            ply=13,
            best_move="h2e2",
            selected_move="b2e2",
            search_score=12,
            anchor_score=10,
            selected_score=8,
            score_gap_cp=2,
            roll=0.05,
            candidate_depth=3,
            candidate_limit=8,
            margin_cp=20,
            candidate_source="root_candidates",
            candidates=(("h2e2", 10, 0), ("b2e2", 8, 2)),
        )
        audit = RootPerturbationAudit(17, (event,))
        record = GameRecord(
            (),
            None,
            "unresolved",
            RULESET_SIMPLIFIED,
            False,
            start_fen=START_FEN,
            root_perturbation=audit,
        )
        config = self._config()

        report = build_report(
            (record,),
            4,
            1,
            root_perturbation=config,
        )
        metadata = training_metadata(
            4,
            1,
            None,
            "builtin",
            "builtin",
            (record,),
            0,
            root_perturbation=config,
        )
        packet = _packet_for_record(
            0,
            Opening("test", (), START_FEN, "test", "", "test"),
            record,
        )

        self.assertEqual(
            report["settings"]["root_perturbation"]["seed"],
            17,
        )
        self.assertEqual(
            report["games"][0]["root_perturbation"]["events"][0][
                "anchor_score"
            ],
            10,
        )
        self.assertEqual(metadata["root_perturbation_summary"]["events"], 1)
        self.assertEqual(packet["root_perturbation"]["trigger_count"], 1)

        parsed = json.loads(json.dumps(report, ensure_ascii=False))
        self.assertEqual(
            parsed["games"][0]["root_perturbation"]["events"][0][
                "candidate_depth"
            ],
            event.candidate_depth,
        )

    def test_selfplay_cli_exposes_switch_without_removed_limits(self):
        args = _build_parser().parse_args(
            [
                "--root-perturbation",
                "--root-perturbation-seed",
                "17",
                "--root-perturbation-margin-cp",
                "15",
                "--root-perturbation-candidates",
                "6",
            ]
        )
        self.assertTrue(args.root_perturbation)
        self.assertEqual(args.root_perturbation_seed, 17)
        self.assertEqual(args.root_perturbation_margin_cp, 15)
        self.assertEqual(args.root_perturbation_candidates, 6)
        self.assertFalse(hasattr(args, "root_perturbation_probability"))
        self.assertFalse(hasattr(args, "root_perturbation_max_triggers"))

    def test_ucci_rootcandidates_uses_the_engines_hot_searcher(self):
        output = io.StringIO()
        engine = UcciEngine(io.StringIO(), output)
        engine.position = Position.from_fen(START_FEN)
        engine.rule_history = RuleHistory(engine.position)
        engine.last_best_move = engine.position.legal_moves()[0]
        engine.last_score = 0
        engine.last_depth = 2
        before = engine.position.fen()

        engine.handle(
            "rootcandidates seed 17 margin 1000 limit 8 start 1 end 1"
        )

        lines = output.getvalue().splitlines()
        candidate_lines = [
            line for line in lines if line.startswith("rootcandidate ")
        ]
        self.assertEqual(len(candidate_lines), 1)
        self.assertIn("rootcandidatesok", lines)
        event = json.loads(candidate_lines[0].split(" ", 1)[1])
        self.assertEqual(event["candidate_depth"], 2)
        self.assertEqual(event["candidate_limit"], 8)
        self.assertEqual(event["margin_cp"], 1000)
        self.assertIn(
            event["selected_move"],
            {item["move"] for item in event["candidates"]},
        )
        self.assertIn(
            engine.last_best_move.coordinate(),
            {item["move"] for item in event["candidates"]},
        )
        self.assertEqual(engine.position.fen(), before)

    def test_direct_selection_uses_highest_shallow_score_as_anchor(self):
        config = self._config()
        calls = []
        scores = {
            move: 10 + index for index, move in enumerate(self.moves)
        }
        best = max(
            scores,
            key=lambda move: (scores[move], move.coordinate()),
        )

        def score_moves(position, history, moves, depth):
            calls.append(depth)
            return scores

        selected, event = choose_root_candidate(
            config,
            17,
            self.position,
            self.history,
            None,
            None,
            ROOT_PERTURBATION_DEPTH,
            score_moves,
        )

        self.assertIn(selected, self.moves)
        self.assertIsNotNone(event)
        self.assertEqual(len(calls), 1)
        self.assertGreaterEqual(calls[0], 1)
        self.assertLessEqual(calls[0], ROOT_PERTURBATION_DEPTH)
        self.assertEqual(event.candidate_depth, calls[0])
        self.assertEqual(event.best_move, best.coordinate())
        self.assertEqual(event.anchor_score, scores[best])
        self.assertEqual(event.search_score, event.anchor_score)
        self.assertGreaterEqual(event.candidate_count, 1)
        self.assertLessEqual(
            event.candidate_count,
            min(config.candidate_limit, len(self.moves)),
        )
        self.assertIn(
            selected.coordinate(),
            {item[0] for item in event.candidates},
        )
        self.assertTrue(
            all(item[2] <= config.score_margin_cp for item in event.candidates)
        )

    def test_ucci_direct_rootcandidates_needs_no_main_search(self):
        output = io.StringIO()
        engine = UcciEngine(io.StringIO(), output)
        engine.position = Position.from_fen(START_FEN)
        engine.rule_history = RuleHistory(engine.position)
        engine.last_best_move = None
        engine.last_score = 0
        engine.last_depth = 0
        before = engine.position.fen()

        engine.handle("rootcandidates direct 1")

        lines = output.getvalue().splitlines()
        candidate_lines = [
            line for line in lines if line.startswith("rootcandidate ")
        ]
        self.assertEqual(len(candidate_lines), 1)
        self.assertIn("rootcandidatesok", lines)
        event = json.loads(candidate_lines[0].split(" ", 1)[1])
        self.assertGreaterEqual(event["candidate_depth"], 1)
        self.assertLessEqual(
            event["candidate_depth"], ROOT_PERTURBATION_DEPTH
        )
        self.assertEqual(event["candidate_limit"], ROOT_PERTURBATION_CANDIDATES)
        self.assertEqual(event["margin_cp"], ROOT_PERTURBATION_MARGIN_CP)
        self.assertEqual(event["search_score"], event["anchor_score"])
        self.assertIn(
            event["best_move"],
            {item["move"] for item in event["candidates"]},
        )
        self.assertIn(
            event["selected_move"],
            {item["move"] for item in event["candidates"]},
        )
        self.assertEqual(engine.position.fen(), before)


if __name__ == "__main__":
    unittest.main()
