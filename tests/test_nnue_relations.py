import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from chinese_chess.layout import (
    ADVISOR,
    BLACK,
    CANNON,
    ELEPHANT,
    HORSE,
    KING,
    PAWN,
    PIECES_PER_SIDE,
    RED,
    ROOK,
    square,
)
from chinese_chess.nnue import (
    COMPACT_FEATURE_VERSION,
    NNUEModel,
    NNUEEvaluator,
    RELATION_FEATURES_PER_PERSPECTIVE,
    RELATION_WITH_WEAK_FEATURES_PER_PERSPECTIVE,
    load_model,
    save_model,
)
from chinese_chess.nnue.features import (
    active_features,
    active_weak_relation_features,
    feature_count_for_version,
    full_accumulators,
    global_relation_counts,
    relation_feature_offset,
    weak_relation_counts,
    weak_relation_feature_index,
    weak_relation_role_counts,
)
from chinese_chess.nnue.diagnostics import diagnose_feature_coverage
from chinese_chess.nnue.training import (
    _zero_gradients,
    accumulate_sample_gradients,
    initialize_relation_features,
    initialize_weak_relation_features,
)
from chinese_chess.position import Position, START_FEN
from chinese_chess.search import native_search_available, search
from chinese_chess.training_data import TrainingSample


def make_position(*placements):
    pieces = [0] * 14
    for piece, squares in placements:
        for square_index in squares:
            pieces[piece] |= 1 << square_index
    return Position(pieces, RED)


def integer_model(seed, relation_features=RELATION_FEATURES_PER_PERSPECTIVE):
    generator = np.random.default_rng(seed)

    def weights(shape, low=-2, high=3):
        return generator.integers(
            low,
            high,
            shape,
            dtype=np.int32,
        ).astype(np.float32)

    return NNUEModel(
        weights(
            (
                feature_count_for_version(
                    COMPACT_FEATURE_VERSION,
                    relation_features,
                ),
                128,
            )
        ),
        weights((256, 16), -1, 2),
        np.zeros(16, dtype=np.float32),
        weights((16, 32), -1, 2),
        np.zeros(32, dtype=np.float32),
        weights((32, 1), -1, 2),
        np.zeros(1, dtype=np.float32),
        COMPACT_FEATURE_VERSION,
        relation_features,
    )


def native_arguments(model):
    from chinese_chess.nnue.model import PARAMETER_NAMES

    buffers = tuple(
        np.ascontiguousarray(
            getattr(model, name),
            dtype=np.float32,
        ).reshape(-1)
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


class RelationFeatureTests(unittest.TestCase):
    def test_attack_and_protection_counts_cover_key_piece_relations(self):
        facing_kings = make_position(
            (KING, (square(4, 0),)),
            (PIECES_PER_SIDE + KING, (square(4, 9),)),
        )
        self.assertEqual(
            global_relation_counts(facing_kings),
            (1, 1, 0, 0),
        )

        rook = make_position(
            (KING, (square(4, 0),)),
            (PIECES_PER_SIDE + KING, (square(4, 9),)),
            (ROOK, (square(4, 5),)),
        )
        self.assertEqual(global_relation_counts(rook), (1, 0, 1, 0))

        cannon = make_position(
            (KING, (square(4, 0),)),
            (PIECES_PER_SIDE + KING, (square(4, 9),)),
            (CANNON, (square(4, 4),)),
            (PAWN, (square(4, 3), square(4, 6))),
        )
        self.assertEqual(global_relation_counts(cannon), (1, 0, 1, 0))

        horse = make_position(
            (KING, (square(5, 0),)),
            (PIECES_PER_SIDE + KING, (square(3, 9),)),
            (HORSE, (square(3, 4),)),
            (PIECES_PER_SIDE + ROOK, (square(4, 2),)),
        )
        self.assertEqual(global_relation_counts(horse), (1, 0, 0, 0))
        blocked_horse = make_position(
            (KING, (square(5, 0),)),
            (PIECES_PER_SIDE + KING, (square(3, 9),)),
            (HORSE, (square(3, 4),)),
            (PAWN, (square(3, 3),)),
            (PIECES_PER_SIDE + ROOK, (square(4, 2),)),
        )
        self.assertEqual(
            global_relation_counts(blocked_horse),
            (0, 0, 0, 0),
        )

        three_relations = make_position(
            (KING, (square(4, 0),)),
            (PIECES_PER_SIDE + KING, (square(5, 9),)),
            (ROOK, tuple(square(col, 4) for col in range(3))),
            (
                PIECES_PER_SIDE + ROOK,
                tuple(square(col, 2) for col in range(3)),
            ),
        )
        self.assertEqual(
            global_relation_counts(three_relations),
            (3, 3, 4, 4),
        )

    def test_weak_relation_counts_cover_all_attackers(self):
        cases = (
            (
                "pawn crossing river",
                make_position(
                    (PAWN, (square(4, 5),)),
                    (PIECES_PER_SIDE + ROOK, (square(4, 6),)),
                    (PIECES_PER_SIDE + PAWN, (square(3, 5),)),
                    (PIECES_PER_SIDE + ADVISOR, (square(5, 5),)),
                ),
                (1, 0, 1, 1, 0, 0, 0, 1),
            ),
            (
                "advisor attack",
                make_position(
                    (ADVISOR, (square(4, 1),)),
                    (PIECES_PER_SIDE + ROOK, (square(3, 0),)),
                    (PIECES_PER_SIDE + HORSE, (square(5, 2),)),
                ),
                (1, 1, 0, 0, 0, 0, 0, 0),
            ),
            (
                "elephant eye blocker",
                make_position(
                    (ELEPHANT, (square(4, 2),)),
                    (
                        PIECES_PER_SIDE + ROOK,
                        (square(2, 0), square(6, 0)),
                    ),
                    (PIECES_PER_SIDE + PAWN, (square(3, 1),)),
                ),
                (1, 0, 0, 0, 0, 0, 0, 0),
            ),
            (
                "horse leg blockers",
                make_position(
                    (HORSE, (square(4, 4),)),
                    (PAWN, (square(3, 4), square(5, 4))),
                    (
                        PIECES_PER_SIDE + ROOK,
                        (square(2, 3), square(6, 3)),
                    ),
                    (PIECES_PER_SIDE + CANNON, (square(3, 6),)),
                ),
                (0, 1, 0, 0, 0, 0, 0, 0),
            ),
            (
                "rook nearest target and cannon screen",
                make_position(
                    (ROOK, (square(4, 5),)),
                    (PIECES_PER_SIDE + ROOK, (square(4, 3),)),
                    (PIECES_PER_SIDE + CANNON, (square(4, 1),)),
                ),
                (1, 0, 0, 0, 2, 0, 0, 0),
            ),
            (
                "cannon screen",
                make_position(
                    (CANNON, (square(4, 5),)),
                    (PAWN, (square(4, 4),)),
                    (PIECES_PER_SIDE + ROOK, (square(4, 3),)),
                ),
                (1, 0, 0, 0, 0, 0, 0, 1),
            ),
            (
                "king attacks adjacent targets",
                make_position(
                    (KING, (square(4, 0),)),
                    (
                        PIECES_PER_SIDE + PAWN,
                        (square(3, 0), square(5, 0), square(4, 1)),
                    ),
                ),
                (0, 0, 0, 3, 0, 0, 0, 0),
            ),
        )
        for name, position, expected in cases:
            with self.subTest(case=name):
                self.assertEqual(weak_relation_counts(position), expected)

    def test_weak_relation_rows_encode_value_groups_and_perspective(self):
        position = make_position(
            (PAWN, (square(4, 5),)),
            (PIECES_PER_SIDE + ROOK, (square(4, 6),)),
            (PIECES_PER_SIDE + PAWN, (square(3, 5),)),
            (PIECES_PER_SIDE + ADVISOR, (square(5, 5),)),
        )
        counts = weak_relation_counts(position)
        self.assertEqual(
            weak_relation_role_counts(counts, RED),
            (1, 0, 1, 1, 0, 0, 0, 1),
        )
        self.assertEqual(
            active_weak_relation_features(position, RED),
            (
                weak_relation_feature_index(RED, 0, 0, 1),
                weak_relation_feature_index(RED, 0, 2, 1),
                weak_relation_feature_index(RED, 0, 3, 1),
                weak_relation_feature_index(RED, 1, 3, 1),
            ),
        )
        self.assertEqual(
            active_weak_relation_features(position, BLACK),
            (
                weak_relation_feature_index(BLACK, 0, 3, 1),
                weak_relation_feature_index(BLACK, 1, 0, 1),
                weak_relation_feature_index(BLACK, 1, 2, 1),
                weak_relation_feature_index(BLACK, 1, 3, 1),
            ),
        )
        self.assertEqual(
            weak_relation_feature_index(RED, 0, 0, 1),
            relation_feature_offset()
            + RELATION_FEATURES_PER_PERSPECTIVE,
        )
        self.assertEqual(
            weak_relation_feature_index(BLACK, 1, 3, 99),
            relation_feature_offset()
            + RELATION_WITH_WEAK_FEATURES_PER_PERSPECTIVE
            - 1,
        )

    def test_relation_rows_encode_perspective_roles_and_nonzero_buckets(self):
        self.assertEqual(RELATION_FEATURES_PER_PERSPECTIVE, 12)
        self.assertEqual(
            feature_count_for_version(
                COMPACT_FEATURE_VERSION,
                RELATION_FEATURES_PER_PERSPECTIVE,
            ),
            704,
        )
        offset = relation_feature_offset()
        self.assertEqual(offset, 692)
        cannon = make_position(
            (KING, (square(4, 0),)),
            (PIECES_PER_SIDE + KING, (square(4, 9),)),
            (CANNON, (square(4, 4),)),
            (PAWN, (square(4, 3), square(4, 6))),
        )
        red_relations = tuple(
            feature_id
            for feature_id in active_features(
                cannon,
                RED,
                COMPACT_FEATURE_VERSION,
                RELATION_FEATURES_PER_PERSPECTIVE,
            )
            if feature_id >= offset
        )
        black_relations = tuple(
            feature_id
            for feature_id in active_features(
                cannon,
                BLACK,
                COMPACT_FEATURE_VERSION,
                RELATION_FEATURES_PER_PERSPECTIVE,
            )
            if feature_id >= offset
        )
        self.assertEqual(
            red_relations,
            (offset, offset + 6),
        )
        self.assertEqual(
            black_relations,
            (offset + 3, offset + 9),
        )

        three_relations = make_position(
            (KING, (square(4, 0),)),
            (PIECES_PER_SIDE + KING, (square(5, 9),)),
            (ROOK, tuple(square(col, 4) for col in range(3))),
            (
                PIECES_PER_SIDE + ROOK,
                tuple(square(col, 2) for col in range(3)),
            ),
        )
        active = active_features(
            three_relations,
            RED,
            COMPACT_FEATURE_VERSION,
            RELATION_FEATURES_PER_PERSPECTIVE,
        )
        self.assertIn(offset + 2, active)
        self.assertNotIn(offset + 1, active)
        self.assertTrue(
            all(0 <= feature_id < 704 for feature_id in active)
        )

    def test_compact_model_without_block_has_no_relation_rows(self):
        self.assertEqual(
            feature_count_for_version(COMPACT_FEATURE_VERSION),
            692,
        )
        start = Position.from_fen(START_FEN)
        self.assertTrue(
            all(
                feature_id
                < 692
                for feature_id in active_features(
                    start,
                    RED,
                )
            )
        )

    def test_feature_diagnostics_report_relation_rows(self):
        sample = TrainingSample(
            Position.from_fen(START_FEN),
            1,
            50,
            4,
            100,
            0,
            1,
            2,
            "opening-a",
            "game-a",
        )
        report = diagnose_feature_coverage(
            [sample],
            [],
            model=integer_model(62),
        )
        self.assertEqual(
            report["relation_features"],
            RELATION_FEATURES_PER_PERSPECTIVE,
        )
        self.assertEqual(
            report["train_frequency_relations"]["maximum"],
            2,
        )


class RelationIncrementalTests(unittest.TestCase):
    def test_incremental_accumulators_follow_moves_captures_and_undo(self):
        model = integer_model(41)
        position = Position.from_fen(
            "CRH1k1e2/3ca4/4ea3/9/2hr5/9/9/4E4/4A4/4KA3 w - - 0 1"
        )
        context = NNUEEvaluator(model).new_context(position)
        generator = random.Random(9)
        stack = []
        checkpoints = [context.accumulators.copy()]
        for _ in range(140):
            legal = position.legal_moves()
            if stack and (not legal or generator.random() < 0.35):
                context.pop()
                position.pop(stack.pop())
                checkpoints.pop()
            else:
                move = generator.choice(legal)
                undo = position.push(move)
                context.push(move, undo[1])
                stack.append(undo)
                checkpoints.append(context.accumulators.copy())
            rebuilt = full_accumulators(
                model.feature_weights,
                position,
                model.feature_version,
            )
            np.testing.assert_array_equal(context.accumulators, rebuilt)
            self.assertEqual(
                context.score_for_side(position),
                int(round(model.score(rebuilt, position.side))),
            )
            np.testing.assert_array_equal(
                context.accumulators,
                checkpoints[-1],
            )

        while stack:
            context.pop()
            position.pop(stack.pop())
            checkpoints.pop()
        rebuilt = full_accumulators(
            model.feature_weights,
            position,
            model.feature_version,
        )
        np.testing.assert_array_equal(context.accumulators, rebuilt)


    def test_weak_relation_context_matches_full_rebuild(self):
        model = integer_model(
            42,
            RELATION_WITH_WEAK_FEATURES_PER_PERSPECTIVE,
        )
        position = Position.from_fen(START_FEN)
        context = NNUEEvaluator(model).new_context(position)
        generator = random.Random(19)
        stack = []
        for _ in range(30):
            move = generator.choice(tuple(position.legal_moves()))
            undo = position.push(move)
            context.push(move, undo[1])
            stack.append(undo)
            rebuilt = full_accumulators(
                model.feature_weights,
                position,
                model.feature_version,
            )
            np.testing.assert_array_equal(context.accumulators, rebuilt)
        while stack:
            context.pop()
            position.pop(stack.pop())
            rebuilt = full_accumulators(
                model.feature_weights,
                position,
                model.feature_version,
            )
            np.testing.assert_array_equal(context.accumulators, rebuilt)


class RelationMigrationTests(unittest.TestCase):
    def test_lossless_migration_adds_zero_relation_rows(self):
        positions = (
            Position.from_fen(START_FEN),
            make_position(
                (KING, (square(4, 0),)),
                (PIECES_PER_SIDE + KING, (square(4, 9),)),
                (CANNON, (square(4, 4),)),
                (PAWN, (square(4, 3), square(4, 6))),
            ),
            make_position(
                (KING, (square(4, 0),)),
                (PIECES_PER_SIDE + KING, (square(5, 9),)),
                (ROOK, (square(0, 4),)),
            ),
        )
        source = integer_model(53, 0)
        migrated = initialize_relation_features(source)
        self.assertEqual(
            migrated.feature_version,
            COMPACT_FEATURE_VERSION,
        )
        self.assertEqual(
            migrated.relation_features,
            RELATION_FEATURES_PER_PERSPECTIVE,
        )
        self.assertTrue(
            np.all(
                migrated.feature_weights[
                    -RELATION_FEATURES_PER_PERSPECTIVE:
                ]
                == 0.0
            )
        )
        for position in positions:
            source_accumulators = full_accumulators(
                source.feature_weights,
                position,
                source.feature_version,
            )
            migrated_accumulators = full_accumulators(
                migrated.feature_weights,
                position,
                migrated.feature_version,
            )
            np.testing.assert_array_equal(
                migrated_accumulators,
                source_accumulators,
            )
            self.assertEqual(
                migrated.score(
                    migrated_accumulators,
                    position.side,
                ),
                source.score(
                    source_accumulators,
                    position.side,
                ),
            )

        sample = TrainingSample(
            Position.from_fen(START_FEN),
            1,
            50,
            4,
            100,
            0,
            1,
            2,
            "opening-a",
            "game-a",
        )
        gradients = _zero_gradients(migrated)
        accumulate_sample_gradients(
            migrated,
            sample,
            gradients,
        )
        self.assertGreater(
            float(
                np.max(
                    np.abs(
                        gradients["feature_weights"][
                            -RELATION_FEATURES_PER_PERSPECTIVE:
                        ]
                    )
                )
            ),
            0.0,
        )

    def test_weak_relation_migration_appends_zero_rows_without_changing_score(self):
        source = integer_model(67, RELATION_FEATURES_PER_PERSPECTIVE)
        migrated = initialize_weak_relation_features(source)
        added_rows = (
            RELATION_WITH_WEAK_FEATURES_PER_PERSPECTIVE
            - RELATION_FEATURES_PER_PERSPECTIVE
        )
        self.assertEqual(
            migrated.relation_features,
            RELATION_WITH_WEAK_FEATURES_PER_PERSPECTIVE,
        )
        np.testing.assert_array_equal(
            migrated.feature_weights[:704],
            source.feature_weights,
        )
        self.assertTrue(
            np.all(migrated.feature_weights[-added_rows:] == 0.0)
        )
        position = Position.from_fen(
            "3k5/9/9/4r4/3pP4/9/9/9/9/4K4 w - - 0 1"
        )
        source_accumulators = full_accumulators(
            source.feature_weights,
            position,
            source.feature_version,
        )
        migrated_accumulators = full_accumulators(
            migrated.feature_weights,
            position,
            migrated.feature_version,
        )
        np.testing.assert_array_equal(
            migrated_accumulators,
            source_accumulators,
        )
        self.assertEqual(
            migrated.score(migrated_accumulators, position.side),
            source.score(source_accumulators, position.side),
        )
        sample = TrainingSample(
            position,
            1,
            50,
            4,
            100,
            0,
            1,
            2,
            "opening-a",
            "game-a",
        )
        gradients = _zero_gradients(migrated)
        accumulate_sample_gradients(migrated, sample, gradients)
        self.assertGreater(
            float(
                np.max(
                    np.abs(
                        gradients["feature_weights"][-added_rows:]
                    )
                )
            ),
            0.0,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weak-relations.npz"
            save_model(path, migrated)
            loaded = load_model(path)
        self.assertEqual(
            loaded.relation_features,
            RELATION_WITH_WEAK_FEATURES_PER_PERSPECTIVE,
        )
        np.testing.assert_array_equal(
            loaded.feature_weights,
            migrated.feature_weights,
        )

    def test_relation_model_round_trip_preserves_layout_metadata(self):
        model = initialize_relation_features(integer_model(
            59,
            0,
        ))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "relations.npz"
            save_model(path, model)
            loaded = load_model(path)
        self.assertEqual(
            loaded.feature_version,
            COMPACT_FEATURE_VERSION,
        )
        self.assertEqual(
            loaded.relation_features,
            RELATION_FEATURES_PER_PERSPECTIVE,
        )
        self.assertEqual(
            loaded.feature_weights.shape[0],
            704,
        )
        np.testing.assert_array_equal(
            loaded.feature_weights,
            model.feature_weights,
        )


@unittest.skipUnless(
    native_search_available(),
    "optional native search extension is not built",
)
class NativeRelationTests(unittest.TestCase):
    def test_native_weak_counts_match_python_along_play(self):
        from chinese_chess import _search_native

        position = Position.from_fen(START_FEN)
        generator = random.Random(20261223)
        for _ in range(120):
            self.assertEqual(
                _search_native.weak_relation_counts_native(position),
                weak_relation_counts(position),
                position.fen(),
            )
            legal = tuple(position.legal_moves())
            if not legal:
                break
            position.push(generator.choice(legal))

    def test_native_weak_relation_evaluation_and_search_match_python(self):
        from chinese_chess import _search_native

        model = integer_model(
            63,
            RELATION_WITH_WEAK_FEATURES_PER_PERSPECTIVE,
        )
        evaluator = NNUEEvaluator(model)
        arguments = native_arguments(model)
        positions = (
            Position.from_fen(START_FEN),
            Position.from_fen(
                "3a1k3/3a5/9/5p3/2R6/9/1N7/6r2/9/3A1K3 "
                "w - - 0 1"
            ),
            Position.from_fen(
                "3k5/9/9/4r4/3pP4/9/9/9/9/4K4 w - - 0 1"
            ),
        )
        for position in positions:
            with self.subTest(fen=position.fen()):
                expected_score = evaluator.new_context(
                    position
                ).score_for_side(position)
                actual_score = _search_native.evaluate_native(
                    position,
                    arguments,
                )
                self.assertEqual(actual_score, expected_score)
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

    def test_native_relation_evaluation_and_search_match_python(self):
        from chinese_chess import _search_native

        model = integer_model(61)
        evaluator = NNUEEvaluator(model)
        arguments = native_arguments(model)
        positions = (
            Position.from_fen(START_FEN),
            Position.from_fen(
                "3a1k3/3a5/9/5p3/2R6/9/1N7/6r2/9/3A1K3 "
                "w - - 0 1"
            ),
            make_position(
                (KING, (square(4, 0),)),
                (PIECES_PER_SIDE + KING, (square(4, 9),)),
                (CANNON, (square(4, 4),)),
                (PAWN, (square(4, 3), square(4, 6))),
            ),
            Position.from_fen(
                "3k5/9/9/9/9/9/9/9/4r4/3AKA3 w - - 0 1"
            ),
        )
        for position in positions:
            with self.subTest(fen=position.fen()):
                expected_score = evaluator.new_context(
                    position
                ).score_for_side(position)
                actual_score = _search_native.evaluate_native(
                    position,
                    arguments,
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


if __name__ == "__main__":
    unittest.main()
