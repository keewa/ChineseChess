import unittest
from time import perf_counter

from chinese_chess.benchmark import BENCHMARK_CASES
from chinese_chess.layout import PIECES_PER_SIDE, ROOK
from chinese_chess.nnue import (
    BUCKET_FEATURE_VERSION,
    COMPACT_FEATURE_VERSION,
    COMPACT_CONDITIONED_FEATURE_VERSION,
    MIRROR_FEATURE_VERSION,
    NNUEModel,
    NNUEEvaluator,
    ROOK_BUCKET_FEATURE_VERSION,
)
from chinese_chess.nnue.training import (
    initialize_rook_buckets_from_compact_model,
)
from chinese_chess.position import Position, START_FEN
from chinese_chess.rules import RuleHistory
from chinese_chess.search import (
    MATE_POLICY_FIRST,
    MATE_POLICY_SHORTEST,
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

    def test_depth_six_middlegame_matches_python(self):
        self.assert_same_search(
            Position.from_fen(
                "CRH1k1e2/3ca4/4ea3/9/2hr5/9/9/4E4/4A4/4KA3 w - - 0 1"
            ),
            6,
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
        ) + buffers + (model.feature_version,)

    def test_static_evaluation_matches_python_across_model_widths(self):
        from chinese_chess import _search_native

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
                    actual = _search_native.evaluate_native(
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
        from chinese_chess import _search_native

        model = NNUEModel.random(
            53,
            feature_version=MIRROR_FEATURE_VERSION,
        )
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
        raw = _search_native.search_native(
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

    def test_legacy_feature_model_matches_between_backends(self):
        model = NNUEModel.random(59, feature_version=1)
        evaluator = NNUEEvaluator(model)
        position = Position.from_fen(
            "3a1k3/3a5/9/5p3/2R6/9/1N7/6r2/9/3A1K3 "
            "w - - 0 1"
        )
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

    def test_conditioned_model_matches_python_and_native_search(self):
        from chinese_chess import _search_native

        position = Position.from_fen(
            "3k5/9/9/9/3P5/9/9/9/9/4K4 w - - 0 1"
        )
        for feature_version in (
            BUCKET_FEATURE_VERSION,
            COMPACT_CONDITIONED_FEATURE_VERSION,
        ):
            with self.subTest(feature_version=feature_version):
                model = NNUEModel.random(
                    61,
                    feature_version=feature_version,
                )
                evaluator = NNUEEvaluator(model)
                expected_score = evaluator.new_context(
                    position
                ).score_for_side(position)
                actual_score = _search_native.evaluate_native(
                    position,
                    self.native_arguments(model),
                )
                self.assertLessEqual(
                    abs(actual_score - expected_score),
                    1,
                )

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

    def test_rook_bucket_model_matches_python_and_native_search(self):
        from chinese_chess import _search_native

        compact = NNUEModel.random(
            67,
            feature_version=COMPACT_FEATURE_VERSION,
        )
        bucketed = initialize_rook_buckets_from_compact_model(compact)
        start = Position.from_fen(START_FEN)
        positions = [start]
        for removed_piece in (
            ROOK,
            PIECES_PER_SIDE + ROOK,
        ):
            pieces = list(start.pieces)
            pieces[removed_piece] = 0
            positions.append(Position(pieces, start.side))
        pieces = list(start.pieces)
        pieces[ROOK] = 0
        pieces[PIECES_PER_SIDE + ROOK] = 0
        positions.append(Position(pieces, start.side))

        evaluator = NNUEEvaluator(bucketed)
        for position in positions:
            with self.subTest(fen=position.fen()):
                expected_score = evaluator.new_context(
                    position
                ).score_for_side(position)
                actual_score = _search_native.evaluate_native(
                    position,
                    self.native_arguments(bucketed),
                )
                self.assertLessEqual(
                    abs(actual_score - expected_score),
                    1,
                )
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

        forced_capture = Position.from_fen(
            "3k5/9/9/9/9/9/9/9/4r4/3AKA3 w - - 0 1"
        )
        compact_raw = _search_native.search_native(
            Position.from_fen(forced_capture.fen()),
            2,
            nnue_model=self.native_arguments(compact),
            profile_nnue=True,
        )
        bucket_raw = _search_native.search_native(
            Position.from_fen(forced_capture.fen()),
            2,
            nnue_model=self.native_arguments(bucketed),
            profile_nnue=True,
        )
        self.assertEqual(bucket_raw[:6], compact_raw[:6])
        self.assertEqual(
            bucket_raw[6]["orientation_flips"],
            compact_raw[6]["orientation_flips"],
        )
        self.assertGreater(
            bucket_raw[6]["accumulator_refreshes"],
            compact_raw[6]["accumulator_refreshes"],
        )


if __name__ == "__main__":
    unittest.main()
