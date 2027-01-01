import unittest
from time import perf_counter

from chinese_chess.search.benchmark import BENCHMARK_CASES
from chinese_chess.nnue import (
    NNUEModel,
    NNUEEvaluator,
)
from chinese_chess.core.position import Position, START_FEN
from chinese_chess.core.rules import RuleHistory
from chinese_chess.search import (
    MATE_POLICY_FIRST,
    MATE_POLICY_SHORTEST,
    Searcher,
    native_search_available,
    search,
)
from tests.rule_cases import RULE_CASES


class SearchBackendFallbackTests(unittest.TestCase):
    def test_python_backend_is_always_available(self):
        position = Position.from_fen(START_FEN)
        result = search(position, 2, backend="python")

        self.assertEqual(result.depth, 2)
        self.assertIsNotNone(result.best_move)

    def test_auto_supports_iteration_callbacks(self):
        position = Position.from_fen(START_FEN)
        observed = []
        result = search(
            position,
            2,
            on_iteration=observed.append,
            backend="auto",
        )
        expected = search(position, 2, backend="python")

        self.assertEqual(result, expected)
        self.assertEqual([item.depth for item in observed], [1, 2])

    def test_auto_supports_nnue_evaluator(self):
        position = Position.from_fen(START_FEN)
        evaluator = NNUEEvaluator(NNUEModel.random(17))
        result = search(position, 2, evaluator=evaluator, backend="auto")
        expected = search(
            position,
            2,
            evaluator=evaluator,
            backend="python",
        )

        self.assertEqual(result, expected)


@unittest.skipUnless(
    native_search_available(),
    "optional native search extension is not built",
)
class NativeSearchParityTests(unittest.TestCase):
    def assert_same_search(self, position, depth, **options):
        expected = search(position, depth, backend="python", **options)
        actual = search(position, depth, backend="native", **options)
        self.assertEqual(actual, expected)

    def test_representative_positions_match_python(self):
        for case in BENCHMARK_CASES:
            with self.subTest(case=case.name):
                self.assert_same_search(
                    Position.from_fen(case.fen),
                    case.depth,
                )

    def test_mate_finish_policies_match_python(self):
        position = Position.from_fen(
            "3aka3/4a4/9/1N7/9/9/9/9/9/3K5 w - - 0 1"
        )
        for policy in (MATE_POLICY_FIRST, MATE_POLICY_SHORTEST):
            with self.subTest(policy=policy):
                self.assert_same_search(
                    position,
                    6,
                    mate_policy=policy,
                )

    def test_node_limits_match_python(self):
        position = Position.from_fen(START_FEN)
        for limit in (1, 100, 1_000, 5_000):
            with self.subTest(limit=limit):
                self.assert_same_search(
                    position,
                    5,
                    node_limit=limit,
                )

    def test_rule_histories_match_python(self):
        names = (
            "single_long_check_on_search_repetition",
            "mutual_long_check_on_search_repetition",
            "unclassified_chase_is_simplified_repetition_draw",
            "synthetic_neutral_repetition",
            "synthetic_single_long_chase_same_piece",
            "synthetic_equal_rook_attack_is_long_chase",
            "synthetic_rook_chases_protected_horse",
            "reported_unprotected_cannon_same_piece_long_chase",
            "protected_cannon_same_piece_long_chase",
            "synthetic_cannon_chases_rook",
            "synthetic_natural_limit",
        )
        by_name = {case.name: case for case in RULE_CASES}
        for name in names:
            case = by_name[name]
            history = RuleHistory.from_fen(case.fen, case.moves)
            position = history.rebuild_position()
            with self.subTest(case=name):
                self.assert_same_search(
                    position,
                    2,
                    rule_history=history,
                )

    def test_deadline_returns_a_legal_fallback(self):
        position = Position.from_fen(START_FEN)
        result = search(
            position,
            64,
            deadline=perf_counter() - 1.0,
            backend="native",
        )

        self.assertEqual(result.depth, 0)
        self.assertIn(result.best_move, position.legal_moves())

    def test_running_deadline_interrupts_search(self):
        position = Position.from_fen(START_FEN)
        result = search(
            position,
            64,
            deadline=perf_counter() + 0.01,
            backend="native",
        )

        self.assertLess(result.depth, 64)
        self.assertIn(result.best_move, position.legal_moves())

    def test_stop_callback_interrupts_search(self):
        position = Position.from_fen(START_FEN)
        checks = [0]

        def stop_requested():
            checks[0] += 1
            return checks[0] >= 2

        result = search(
            position,
            64,
            stop_requested=stop_requested,
            backend="native",
        )

        self.assertLess(result.depth, 64)
        self.assertIn(result.best_move, position.legal_moves())

    def test_iteration_callback_reports_progress(self):
        position = Position.from_fen(START_FEN)
        observed = []
        result = search(
            position,
            2,
            on_iteration=observed.append,
            backend="native",
        )
        expected = search(position, 2, backend="python")

        self.assertEqual(result, expected)
        self.assertEqual([item.depth for item in observed], [1, 2])

    def test_explicit_native_supports_nnue_evaluator(self):
        position = Position.from_fen(START_FEN)
        evaluator = NNUEEvaluator(NNUEModel.random(1))
        actual = search(
            position,
            2,
            evaluator=evaluator,
            backend="native",
        )
        expected = search(
            position,
            2,
            evaluator=evaluator,
            backend="python",
        )

        self.assertEqual(actual, expected)


@unittest.skipUnless(
    native_search_available(),
    "optional native search extension is not built",
)
class NativeNNUEAlignmentTests(unittest.TestCase):
    WIDTHS = (
        (128, 16, 32),
        (256, 16, 32),
        (512, 16, 32),
        (128, 32, 64),
    )

    def native_arguments(self, model):
        from numpy import ascontiguousarray, float32
        from chinese_chess.nnue.model import PARAMETER_NAMES

        buffers = tuple(
            ascontiguousarray(getattr(model, name), dtype=float32).reshape(-1)
            for name in PARAMETER_NAMES
        )
        return (
            model.feature_width,
            model.hidden1_width,
            model.hidden2_width,
        ) + buffers + (
            model.feature_version,
            model.relation_features,
        )

    def test_static_evaluation_matches_python_across_model_widths(self):
        from chinese_chess.native import _core

        positions = [
            Position.from_fen(START_FEN),
            Position.from_fen(BENCHMARK_CASES[0].fen),
            Position.from_fen(BENCHMARK_CASES[2].fen),
            Position.from_fen(
                "3a1k3/3a5/9/5p3/2R6/9/1N7/6r2/9/3A1K3 "
                "w - - 0 1"
            ),
            Position.from_fen(
                "3k1a3/5a3/9/3p5/6R2/9/7N1/2r6/9/3K1A3 "
                "w - - 0 1"
            ),
        ]
        for feature_width, hidden1_width, hidden2_width in self.WIDTHS:
            with self.subTest(
                widths=(feature_width, hidden1_width, hidden2_width)
            ):
                model = NNUEModel.random(
                    seed=feature_width + hidden1_width,
                    feature_width=feature_width,
                    hidden1_width=hidden1_width,
                    hidden2_width=hidden2_width,
                )
                evaluator = NNUEEvaluator(model)
                arguments = self.native_arguments(model)
                for position in positions:
                    expected = evaluator.new_context(position).score_for_side(
                        position
                    )
                    actual = _core.evaluate_native(
                        position,
                        arguments,
                    )
                    self.assertLessEqual(abs(actual - expected), 1)

    def test_static_evaluation_handles_non_vector_widths(self):
        import numpy as np

        from chinese_chess.native import _core
        from chinese_chess.nnue import RELATION_FEATURES_PER_PERSPECTIVE

        positions = [
            Position.from_fen(START_FEN),
            Position.from_fen(
                "4ka3/4a4/4e4/9/9/9/9/4E4/4A4/3AK4 b - - 0 1"
            ),
        ]
        configurations = (
            ((13, 7, 5), 0),
            ((37, 9, 17), RELATION_FEATURES_PER_PERSPECTIVE),
        )
        for widths, relation_features in configurations:
            feature_width, hidden1_width, hidden2_width = widths
            model = NNUEModel.random(
                seed=feature_width + hidden2_width,
                feature_width=feature_width,
                hidden1_width=hidden1_width,
                hidden2_width=hidden2_width,
                relation_features=relation_features,
            )
            for name in (
                "hidden1_bias",
                "hidden2_bias",
                "output_bias",
            ):
                values = getattr(model, name)
                values[...] = np.linspace(
                    -0.04,
                    0.04,
                    values.size,
                    dtype=np.float32,
                ).reshape(values.shape)
            evaluator = NNUEEvaluator(model)
            arguments = self.native_arguments(model)
            for position in positions:
                with self.subTest(widths=widths, fen=position.fen):
                    expected = evaluator.new_context(position).score_for_side(
                        position
                    )
                    actual = _core.evaluate_native(
                        position,
                        arguments,
                    )
                    self.assertLessEqual(abs(actual - expected), 1)

    def test_search_results_match_python_with_nnue(self):
        positions = [
            Position.from_fen(START_FEN),
            Position.from_fen(BENCHMARK_CASES[0].fen),
            Position.from_fen(BENCHMARK_CASES[2].fen),
            Position.from_fen(
                "3a1k3/3a5/9/5p3/2R6/9/1N7/6r2/9/3A1K3 "
                "w - - 0 1"
            ),
        ]
        for feature_width, hidden1_width, hidden2_width in self.WIDTHS:
            evaluator = NNUEEvaluator(
                NNUEModel.random(
                    seed=feature_width + hidden2_width,
                    feature_width=feature_width,
                    hidden1_width=hidden1_width,
                    hidden2_width=hidden2_width,
                )
            )
            for position in positions:
                with self.subTest(
                    widths=(feature_width, hidden1_width, hidden2_width),
                    fen=position.fen,
                ):
                    expected = search(
                        position,
                        2,
                        evaluator=evaluator,
                        backend="python",
                    )
                    actual = search(
                        position,
                        2,
                        evaluator=evaluator,
                        backend="native",
                    )
                    self.assertEqual(actual, expected)

    def test_native_search_reports_orientation_refresh_stats(self):
        from chinese_chess.native import _core

        model = NNUEModel.random(53)
        position = Position.from_fen(
            "3a1k3/3a5/9/5p3/2R6/9/1N7/6r2/9/3A1K3 "
            "w - - 0 1"
        )
        evaluator = NNUEEvaluator(model)
        expected = search(
            Position.from_fen(position.fen()),
            2,
            evaluator=evaluator,
            backend="python",
        )
        actual = search(
            Position.from_fen(position.fen()),
            2,
            evaluator=evaluator,
            backend="native",
        )
        self.assertEqual(actual, expected)
        raw = _core.search_native(
            position,
            2,
            nnue_model=self.native_arguments(model),
            profile_nnue=True,
        )
        self.assertEqual(len(raw), 7)
        self.assertGreater(raw[6]["orientation_flips"], 0)
        self.assertGreaterEqual(
            raw[6]["accumulator_refreshes"],
            raw[6]["orientation_flips"],
        )

    def test_transposition_table_is_reused_until_explicitly_cleared(self):
        from chinese_chess.native import _core

        table = _core.NativeTranspositionTable(16)
        position = Position.from_fen(START_FEN)
        first = _core.search_native(
            position,
            5,
            profile_nnue=True,
            transposition_table=table,
        )
        second = _core.search_native(
            position,
            5,
            profile_nnue=True,
            transposition_table=table,
        )

        self.assertEqual(table.generation, 2)
        self.assertEqual(second[1], first[1])
        self.assertLess(second[3], first[3])

        table.clear()
        third = _core.search_native(
            position,
            5,
            profile_nnue=True,
            transposition_table=table,
        )
        self.assertEqual(table.generation, 1)
        self.assertEqual(third[3], first[3])

    def test_searcher_clears_for_new_game_and_evaluator_change(self):
        searcher = Searcher(
            backend="native",
            transposition_size_log=20,
        )
        position = Position.from_fen(START_FEN)
        searcher.search(position, 2, active_transposition_size_log=18)
        self.assertEqual(searcher.transposition_generation, 1)
        self.assertEqual(searcher.active_transposition_size, 1 << 18)

        searcher.search(position, 3, active_transposition_size_log=18)
        self.assertEqual(searcher.transposition_generation, 2)
        self.assertEqual(searcher.active_transposition_size, 1 << 18)

        searcher.clear()
        self.assertEqual(searcher.transposition_generation, 0)

        searcher.search(position, 2, active_transposition_size_log=18)
        searcher.set_evaluator(
            NNUEEvaluator(NNUEModel.random(29))
        )
        self.assertEqual(searcher.transposition_generation, 0)

    def test_size_policy_is_explicit_and_configurable(self):
        from chinese_chess.search import TranspositionSizePolicy

        policy = TranspositionSizePolicy(
            shallow_size_log=17,
            deep_size_log=21,
            deep_depth_threshold=12,
            node_limited_size_log=16,
        )
        self.assertEqual(policy.select(11, None, 22), 17)
        self.assertEqual(policy.select(12, None, 22), 21)
        self.assertEqual(policy.select(30, None, 20), 20)
        self.assertEqual(policy.select(30, 100_000, 22), 16)

    def test_engine_uses_explicit_size_without_guessing_from_depth(self):
        searcher = Searcher(
            backend="native",
            transposition_size_log=20,
        )
        position = Position.from_fen(START_FEN)
        searcher.search(position, 2)
        self.assertEqual(searcher.active_transposition_size, 1 << 20)

        searcher.search(
            position,
            2,
            active_transposition_size_log=18,
        )
        self.assertEqual(searcher.active_transposition_size, 1 << 18)

        with self.assertRaises(ValueError):
            searcher.search(
                position,
                2,
                active_transposition_size_log=21,
            )

    def test_parallel_fixed_depth_returns_legal_result(self):
        position = Position.from_fen(START_FEN)
        searcher = Searcher(
            backend="native",
            threads=3,
            transposition_size_log=20,
            active_transposition_size_log=18,
        )
        result = searcher.search(position, 3)

        self.assertEqual(result.depth, 3)
        self.assertIn(result.best_move, position.legal_moves())
        self.assertGreater(result.nodes, 0)

    def test_parallel_final_result_matches_main_publication(self):
        position = Position.from_fen(
            "rnbakab1r/9/1c4nc1/p3p1p1p/2p6/9/"
            "P1P1P1P1P/3CC4/9/RNBAKABNR b - - 3 3"
        )
        iterations = []
        searcher = Searcher(
            backend="native",
            threads=2,
            transposition_size_log=18,
        )
        result = searcher.search(
            position,
            5,
            mate_policy="first",
            on_iteration=iterations.append,
        )

        last = iterations[-1]
        self.assertEqual(
            result.best_move,
            result.principal_variation[0],
        )
        self.assertEqual(
            result.best_move,
            last.principal_variation[0],
        )
        self.assertEqual(result.depth, last.depth)
        self.assertEqual(result.score, last.score)
        self.assertEqual(
            result.principal_variation,
            last.principal_variation,
        )
        self.assertEqual(
            [info.depth for info in iterations],
            list(range(1, result.depth + 1)),
        )

    def test_shared_search_reuses_table_when_threads_change(self):
        position = Position.from_fen(START_FEN)
        searcher = Searcher(
            backend="native",
            threads=1,
            transposition_size_log=18,
        )

        for expected_generation in (1, 2):
            iterations = []
            if expected_generation == 2:
                searcher.set_threads(3)
            result = searcher.search(
                position,
                5,
                mate_policy="first",
                on_iteration=iterations.append,
            )

            self.assertEqual(
                searcher.transposition_generation,
                expected_generation,
            )
            self.assertEqual(searcher.transposition_size, 1 << 18)
            self.assertEqual(
                result.best_move,
                iterations[-1].principal_variation[0],
            )
            self.assertEqual(result.score, iterations[-1].score)
            self.assertEqual(result.depth, iterations[-1].depth)

    def test_parallel_mate_reports_shortest_distance(self):
        position = Position.from_fen(
            "3aka3/4a4/9/1N7/9/9/9/9/9/3K5 w - - 0 1"
        )

        for policy in (MATE_POLICY_FIRST, MATE_POLICY_SHORTEST):
            for threads in (1, 2, 4):
                with self.subTest(policy=policy, threads=threads):
                    iterations = []
                    searcher = Searcher(
                        backend="native",
                        threads=threads,
                        transposition_size_log=20,
                    )
                    result = searcher.search(
                        position,
                        8,
                        mate_policy=policy,
                        on_iteration=iterations.append,
                    )

                    self.assertEqual(result.mate_plies, 1)
                    self.assertEqual(iterations[-1].mate_plies, 1)
                    self.assertEqual(
                        iterations[-1].score,
                        result.score,
                    )
                    self.assertEqual(
                        iterations[-1].depth,
                        result.depth,
                    )

    def test_parallel_rule_win_matches_single_thread(self):
        position = Position.from_fen(
            "3k1r2c/4P4/b8/P8/p8/9/3p2CCR/4p3B/5p3/4K1B2 w - - 0 1"
        )
        history = RuleHistory(position)
        for coordinate in (
            "g3g9",
            "f9g9",
            "h3h9",
            "g9g0",
            "i2g0",
            "e2e1",
            "e0d0",
            "e1d1",
            "d0e0",
        ):
            move = next(
                move
                for move in position.legal_moves()
                if move.coordinate() == coordinate
            )
            captured = position.piece_at(move.to_square)
            position.push(move)
            history.record_move(position, move, captured)

        results = []
        for threads in (1, 2):
            with self.subTest(threads=threads):
                searcher = Searcher(
                    backend="native",
                    threads=threads,
                    transposition_size_log=20,
                    natural_limit_enabled=False,
                )
                result = searcher.search(
                    position,
                    14,
                    rule_history=history,
                    mate_policy=MATE_POLICY_SHORTEST,
                )
                self.assertIsNotNone(result.mate_plies)
                self.assertEqual(result.score, result.iterations[-1].score)
                self.assertIn(result.best_move, position.legal_moves())
                results.append(result)

        for result in results[1:]:
            self.assertEqual(result.score, results[0].score)

if __name__ == "__main__":
    unittest.main()
