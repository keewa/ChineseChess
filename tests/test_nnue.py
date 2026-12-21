import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from chinese_chess.layout import (
    BLACK,
    KING,
    PIECES_PER_SIDE,
    RED,
    ROOK,
    SQUARE_COUNT,
    iter_bits,
)
from chinese_chess.nnue import (
    BUCKET_FEATURE_VERSION,
    COMPACT_FEATURE_VERSION,
    FEATURE_COUNT,
    FEATURE_VERSION,
    HAS_ROOK_BUCKET,
    MODEL_FORMAT_VERSION,
    MIRROR_FEATURE_VERSION,
    NO_ROOK_BUCKET,
    NNUEEvaluator,
    NNUEModel,
    ROOK_BUCKET_COUNT,
    ROOK_BUCKET_FEATURE_VERSION,
    load_model,
    save_model,
)
from chinese_chess.nnue.features import (
    FULL_FEATURES_PER_PERSPECTIVE,
    active_features,
    conditioning_values,
    feature_block_count_for_version,
    feature_block_offset,
    feature_bucket,
    feature_index,
    feature_count_for_version,
    features_per_feature_block_for_version,
    full_accumulators,
    perspective_bucket,
    rook_bucket,
    uses_conditioning,
)
from chinese_chess.nnue.evaluator import NNUE_SCORE_LIMIT
from chinese_chess.nnue.model import conditioning_count_for_version
from chinese_chess.position import Position, START_FEN
from chinese_chess.search import search


class FullNNUEContext:
    def __init__(self, model):
        self.model = model

    def score_for_side(self, position):
        accumulators = full_accumulators(
            self.model.feature_weights,
            position,
            self.model.feature_version,
        )
        score = int(
            round(
                self.model.score(
                    accumulators,
                    position.side,
                    conditioning_values(
                        position,
                        position.side,
                        self.model.feature_version,
                    ),
                )
            )
        )
        return max(
            -NNUE_SCORE_LIMIT,
            min(NNUE_SCORE_LIMIT, score),
        )

    def push(self, move, captured):
        pass

    def pop(self):
        pass


class FullNNUEEvaluator:
    stateful = False

    def __init__(self, model):
        self.model = model
        self.identifier = "full_" + model.fingerprint[:16]

    def new_context(self, position):
        return FullNNUEContext(self.model)


def flipped_position(position):
    flipped_pieces = [0] * len(position.pieces)
    for piece, mask in enumerate(position.pieces):
        color = piece // 7
        piece_type = piece % 7
        target = (color ^ 1) * 7 + piece_type
        for square_index in iter_bits(mask):
            flipped_pieces[target] |= 1 << (
                SQUARE_COUNT - 1 - square_index
            )
    return Position(flipped_pieces, position.side ^ 1)


def horizontally_mirrored(position):
    mirrored_pieces = [0] * len(position.pieces)
    for piece, mask in enumerate(position.pieces):
        for square_index in iter_bits(mask):
            row, col = divmod(square_index, 9)
            mirrored_pieces[piece] |= 1 << (row * 9 + 8 - col)
    return Position(mirrored_pieces, position.side)


def integer_model(seed, feature_version=FEATURE_VERSION):
    generator = np.random.default_rng(seed)

    def weights(shape, low=-2, high=3):
        return generator.integers(
            low,
            high,
            shape,
            dtype=np.int32,
        ).astype(np.float32)

    return NNUEModel(
        weights((feature_count_for_version(feature_version), 128)),
        weights(
            (
                256 + conditioning_count_for_version(feature_version),
                16,
            ),
            -1,
            2,
        ),
        np.zeros(16, dtype=np.float32),
        weights((16, 32), -1, 2),
        np.zeros(32, dtype=np.float32),
        weights((32, 1), -1, 2),
        np.zeros(1, dtype=np.float32),
        feature_version,
    )


class NNUETests(unittest.TestCase):
    def test_feature_ids_are_bounded_and_color_flip_symmetric(self):
        ids = [
            feature_index(piece, square, perspective)
            for perspective in (RED, BLACK)
            for piece in range(14)
            for square in range(SQUARE_COUNT)
        ]
        self.assertEqual(
            FEATURE_COUNT,
            feature_count_for_version(FEATURE_VERSION),
        )
        self.assertLess(FEATURE_COUNT, FULL_FEATURES_PER_PERSPECTIVE)
        reachable_ids = [feature_id for feature_id in ids if feature_id >= 0]
        self.assertEqual(min(reachable_ids), 0)
        self.assertEqual(max(reachable_ids), FEATURE_COUNT - 1)
        self.assertLess(len(reachable_ids), len(ids))

        position = Position.from_fen(START_FEN)
        flipped = flipped_position(position)
        self.assertEqual(
            sorted(active_features(position, RED)),
            sorted(active_features(flipped, BLACK)),
        )
        self.assertEqual(
            sorted(active_features(position, BLACK)),
            sorted(active_features(flipped, RED)),
        )

    def test_rook_buckets_follow_each_perspectives_own_rooks(self):
        self.assertEqual(ROOK_BUCKET_FEATURE_VERSION, 6)
        self.assertEqual(ROOK_BUCKET_COUNT, 2)
        self.assertEqual(
            feature_block_count_for_version(
                ROOK_BUCKET_FEATURE_VERSION
            ),
            2,
        )
        rows_per_block = features_per_feature_block_for_version(
            ROOK_BUCKET_FEATURE_VERSION
        )
        self.assertEqual(rows_per_block, 692)
        self.assertEqual(
            feature_count_for_version(ROOK_BUCKET_FEATURE_VERSION),
            1384,
        )
        self.assertEqual(
            feature_block_offset(
                ROOK_BUCKET_FEATURE_VERSION,
                HAS_ROOK_BUCKET,
            ),
            rows_per_block,
        )
        with self.assertRaises(ValueError):
            feature_block_offset(ROOK_BUCKET_FEATURE_VERSION, 2)
        self.assertFalse(
            uses_conditioning(ROOK_BUCKET_FEATURE_VERSION)
        )

        start = Position.from_fen(START_FEN)
        pieces_without_rooks = list(start.pieces)
        pieces_without_rooks[ROOK] = 0
        pieces_without_rooks[PIECES_PER_SIDE + ROOK] = 0
        cases = (
            (
                start,
                HAS_ROOK_BUCKET,
                HAS_ROOK_BUCKET,
            ),
            (
                Position(
                    [
                        0
                        if piece == ROOK
                        else mask
                        for piece, mask in enumerate(start.pieces)
                    ],
                    start.side,
                ),
                NO_ROOK_BUCKET,
                HAS_ROOK_BUCKET,
            ),
            (
                Position(
                    [
                        0
                        if piece == PIECES_PER_SIDE + ROOK
                        else mask
                        for piece, mask in enumerate(start.pieces)
                    ],
                    start.side,
                ),
                HAS_ROOK_BUCKET,
                NO_ROOK_BUCKET,
            ),
            (
                Position(pieces_without_rooks, start.side),
                NO_ROOK_BUCKET,
                NO_ROOK_BUCKET,
            ),
        )
        for position, red_bucket, black_bucket in cases:
            with self.subTest(
                red_bucket=red_bucket,
                black_bucket=black_bucket,
            ):
                self.assertEqual(
                    rook_bucket(position, RED),
                    red_bucket,
                )
                self.assertEqual(
                    rook_bucket(position, BLACK),
                    black_bucket,
                )
                for perspective, expected_bucket in (
                    (RED, red_bucket),
                    (BLACK, black_bucket),
                ):
                    feature_ids = active_features(
                        position,
                        perspective,
                        ROOK_BUCKET_FEATURE_VERSION,
                    )
                    start_id = expected_bucket * rows_per_block
                    self.assertTrue(
                        all(
                            start_id
                            <= feature_id
                            < start_id + rows_per_block
                            for feature_id in feature_ids
                        )
                    )

        self.assertEqual(
            feature_bucket(start, RED, ROOK_BUCKET_FEATURE_VERSION),
            HAS_ROOK_BUCKET,
        )
        red_rook_feature = feature_index(
            ROOK,
            0,
            RED,
            feature_version=ROOK_BUCKET_FEATURE_VERSION,
            bucket=NO_ROOK_BUCKET,
        )
        self.assertEqual(
            feature_index(
                ROOK,
                0,
                RED,
                feature_version=ROOK_BUCKET_FEATURE_VERSION,
                bucket=HAS_ROOK_BUCKET,
            ),
            red_rook_feature + rows_per_block,
        )
        flipped = flipped_position(start)
        self.assertEqual(
            sorted(
                active_features(
                    start,
                    RED,
                    ROOK_BUCKET_FEATURE_VERSION,
                )
            ),
            sorted(
                active_features(
                    flipped,
                    BLACK,
                    ROOK_BUCKET_FEATURE_VERSION,
                )
            ),
        )

        model = integer_model(67, ROOK_BUCKET_FEATURE_VERSION)
        self.assertEqual(model.feature_weights.shape[0], 1384)
        self.assertEqual(model.input_width, 256)
        self.assertEqual(model.conditioning_width, 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rook-buckets.npz"
            save_model(path, model)
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(
                    archive["metadata"].astype(np.uint8).tobytes().decode(
                        "utf-8"
                    )
                )
            loaded = load_model(path)
        self.assertEqual(loaded.feature_version, 6)
        self.assertEqual(metadata["feature_blocks"], 2)
        self.assertEqual(metadata["features_per_block"], 692)
        self.assertEqual(metadata["feature_count"], 1384)
        self.assertEqual(
            metadata["feature_layout"],
            "reachable_rook_buckets",
        )

    def test_model_file_round_trip_is_versioned_and_read_only(self):
        model = NNUEModel.random(7)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            save_model(path, model)
            loaded = load_model(path)

            self.assertEqual(
                loaded.fingerprint,
                model.fingerprint,
            )
            for name, value in model.parameters().items():
                np.testing.assert_array_equal(
                    loaded.parameters()[name],
                    value,
                )
                self.assertFalse(
                    loaded.parameters()[name].flags.writeable
                )
            with np.load(path, allow_pickle=False) as archive:
                self.assertEqual(
                    archive["metadata"].dtype,
                    np.uint8,
                )
            self.assertEqual(MODEL_FORMAT_VERSION, 1)
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(
                    archive["metadata"].astype(np.uint8).tobytes().decode(
                        "utf-8"
                    )
                )
            self.assertEqual(
                metadata["feature_version"],
                FEATURE_VERSION,
            )
            self.assertEqual(
                metadata["feature_count"],
                feature_count_for_version(FEATURE_VERSION),
            )
            self.assertEqual(
                metadata["features_per_perspective"],
                feature_count_for_version(FEATURE_VERSION),
            )
            self.assertEqual(metadata["feature_layout"], "reachable")

    def test_side_file_mirror_scores_match_in_current_feature_version(self):
        fen = (
            "3a1k3/3a5/9/5p3/2R6/9/1N7/6r2/9/3A1K3 "
            "w - - 0 1"
        )
        position = Position.from_fen(fen)
        mirrored = horizontally_mirrored(position)
        model = integer_model(37, MIRROR_FEATURE_VERSION)

        for current, reversed_board in (
            (position, mirrored),
            (mirrored, position),
        ):
            accumulators = full_accumulators(
                model.feature_weights,
                current,
                MIRROR_FEATURE_VERSION,
            )
            other = full_accumulators(
                model.feature_weights,
                reversed_board,
                MIRROR_FEATURE_VERSION,
            )
            self.assertEqual(
                int(round(model.score(accumulators, current.side))),
                int(round(model.score(other, current.side))),
            )

    def test_mirror_feature_version_remains_loadable_for_inference(self):
        model = NNUEModel.random(
            41,
            feature_version=MIRROR_FEATURE_VERSION,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mirror.npz"
            save_model(path, model)
            loaded = load_model(path)
        self.assertEqual(
            loaded.feature_version,
            MIRROR_FEATURE_VERSION,
        )
        position = Position.from_fen(START_FEN)
        accumulators = full_accumulators(
            loaded.feature_weights,
            position,
            loaded.feature_version,
        )
        self.assertIsInstance(
            loaded.score(accumulators, position.side),
            float,
        )

    def test_conditioning_follows_each_perspective_king_location(self):
        model = integer_model(47, BUCKET_FEATURE_VERSION)
        self.assertEqual(
            feature_count_for_version(BUCKET_FEATURE_VERSION),
            model.feature_weights.shape[0],
        )
        self.assertEqual(model.input_width, 258)
        self.assertEqual(model.conditioning_width, 2)

        start = Position.from_fen(START_FEN)
        self.assertEqual(
            perspective_bucket(start, RED, BUCKET_FEATURE_VERSION),
            0,
        )
        self.assertEqual(
            perspective_bucket(start, BLACK, BUCKET_FEATURE_VERSION),
            0,
        )
        self.assertEqual(
            conditioning_values(start, RED, BUCKET_FEATURE_VERSION),
            (0.0, 0.0),
        )

        mixed = Position.from_fen(
            "3k5/9/9/9/9/9/9/9/9/4K4 w - - 0 1"
        )
        self.assertEqual(
            conditioning_values(mixed, RED, BUCKET_FEATURE_VERSION),
            (0.0, 1.0),
        )
        self.assertEqual(
            conditioning_values(mixed, BLACK, BUCKET_FEATURE_VERSION),
            (1.0, 0.0),
        )
        self.assertTrue(
            all(
                feature_id
                < feature_count_for_version(BUCKET_FEATURE_VERSION)
                for perspective in (RED, BLACK)
                for feature_id in active_features(
                    mixed,
                    perspective,
                    BUCKET_FEATURE_VERSION,
                )
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conditioned.npz"
            save_model(path, model)
            loaded = load_model(path)
        self.assertEqual(loaded.feature_version, BUCKET_FEATURE_VERSION)
        self.assertEqual(
            loaded.feature_weights.shape[0],
            feature_count_for_version(BUCKET_FEATURE_VERSION),
        )
        self.assertEqual(loaded.input_width, 258)
        self.assertEqual(loaded.conditioning_width, 2)

    def test_direct_score_matches_forward_for_both_sides(self):
        model = integer_model(31)
        position = Position.from_fen(START_FEN)
        accumulators = full_accumulators(model.feature_weights, position)
        for side in (RED, BLACK):
            with self.subTest(side=side):
                self.assertEqual(
                    model.score(accumulators, side),
                    model.forward(accumulators, side).score,
                )

    def test_incremental_accumulators_match_a_full_rebuild(self):
        model = NNUEModel.random(11)
        evaluator = NNUEEvaluator(model)
        position = Position.from_fen(
            "CRH1k1e2/3ca4/4ea3/9/2hr5/9/9/4E4/4A4/4KA3 w - - 0 1"
        )
        context = evaluator.new_context(position)
        root = full_accumulators(
            model.feature_weights,
            position,
            model.feature_version,
        )
        np.testing.assert_array_equal(context.accumulators, root)

        capture = next(
            move
            for move in position.legal_moves()
            if position.piece_at(move.to_square) is not None
        )
        captured = position.piece_at(capture.to_square)
        undo = position.push(capture)
        context.push(capture, captured)

        rebuilt = full_accumulators(
            model.feature_weights,
            position,
            model.feature_version,
        )
        np.testing.assert_allclose(
            context.accumulators,
            rebuilt,
            atol=1e-4,
        )
        self.assertEqual(
            context.score_for_side(position),
            int(round(model.score(rebuilt, position.side))),
        )

        context.pop()
        position.pop(undo)
        np.testing.assert_array_equal(context.accumulators, root)

    def test_incremental_accumulators_follow_orientation_changes(self):
        for fen in (
            "3a1k3/3a5/9/5p3/2R6/9/1N7/6r2/9/3A1K3 "
            "w - - 0 1",
            "3k1a3/5a3/9/3p5/6R2/9/7N1/2r6/9/3K1A3 "
            "b - - 0 1",
        ):
            with self.subTest(fen=fen):
                model = NNUEModel.random(
                    43,
                    feature_version=MIRROR_FEATURE_VERSION,
                )
                position = Position.from_fen(fen)
                evaluator = NNUEEvaluator(model)
                context = evaluator.new_context(position)
                root = full_accumulators(
                    model.feature_weights,
                    position,
                    model.feature_version,
                )
                move = next(
                    move
                    for move in position.legal_moves()
                    if (
                        move.piece % 7 == KING
                        and move.to_square % 9 == 4
                    )
                )
                undo = position.push(move)
                context.push(move, undo[1])

                rebuilt = full_accumulators(
                    model.feature_weights,
                    position,
                    model.feature_version,
                )
                np.testing.assert_allclose(
                    context.accumulators,
                    rebuilt,
                    atol=1e-4,
                )
                self.assertEqual(
                    context.score_for_side(position),
                    int(round(model.score(rebuilt, position.side))),
                )

                context.pop()
                position.pop(undo)
                np.testing.assert_array_equal(
                    context.accumulators,
                    root,
                )

    def test_last_rook_capture_refreshes_bucket_and_undo_restores(self):
        model = NNUEModel.random(
            47,
            feature_version=ROOK_BUCKET_FEATURE_VERSION,
        )
        position = Position.from_fen(
            "3k5/9/9/9/9/9/9/9/4r4/3AKA3 w - - 0 1"
        )
        evaluator = NNUEEvaluator(model)
        context = evaluator.new_context(position)
        self.assertEqual(
            context.buckets,
            (NO_ROOK_BUCKET, HAS_ROOK_BUCKET),
        )
        root = context.accumulators.copy()
        move = next(
            move
            for move in position.legal_moves()
            if (
                move.piece % 7 == KING
                and move.to_square == 13
            )
        )
        self.assertEqual(
            position.piece_at(move.to_square),
            PIECES_PER_SIDE + ROOK,
        )
        undo = position.push(move)
        context.push(move, undo[1])

        self.assertEqual(
            context.buckets,
            (NO_ROOK_BUCKET, NO_ROOK_BUCKET),
        )
        self.assertIsNotNone(context.history[-1][2])
        rebuilt = full_accumulators(
            model.feature_weights,
            position,
            model.feature_version,
        )
        np.testing.assert_allclose(
            context.accumulators,
            rebuilt,
            atol=1e-4,
        )
        self.assertEqual(
            context.score_for_side(position),
            int(round(model.score(rebuilt, position.side))),
        )

        context.pop()
        position.pop(undo)
        self.assertEqual(
            context.buckets,
            (NO_ROOK_BUCKET, HAS_ROOK_BUCKET),
        )
        np.testing.assert_array_equal(context.accumulators, root)

    def test_conditioning_changes_follow_king_without_rebuilding_accumulators(self):
        model = NNUEModel.random(
            51,
            feature_version=BUCKET_FEATURE_VERSION,
        )
        position = Position.from_fen(
            "3k5/9/9/9/3P5/9/9/9/9/4K4 w - - 0 1"
        )
        evaluator = NNUEEvaluator(model)
        context = evaluator.new_context(position)
        root = full_accumulators(
            model.feature_weights,
            position,
            model.feature_version,
        )
        self.assertEqual(
            conditioning_values(
                position,
                position.side,
                model.feature_version,
            ),
            (0.0, 1.0),
        )
        move = next(
            move
            for move in position.legal_moves()
            if move.piece % 7 == KING and move.to_square % 9 == 3
        )
        undo = position.push(move)
        context.push(move, undo[1])
        rebuilt = full_accumulators(
            model.feature_weights,
            position,
            model.feature_version,
        )
        np.testing.assert_allclose(
            context.accumulators,
            rebuilt,
            atol=1e-4,
        )
        self.assertEqual(
            conditioning_values(
                position,
                position.side,
                model.feature_version,
            ),
            (1.0, 1.0),
        )
        context.pop()
        position.pop(undo)
        np.testing.assert_array_equal(context.accumulators, root)
        self.assertEqual(
            conditioning_values(
                position,
                position.side,
                model.feature_version,
            ),
            (0.0, 1.0),
        )

    def test_incremental_and_rebuilt_evaluators_search_identically(self):
        model = integer_model(19)
        position = Position.from_fen(
            "5a3/3k5/3aR4/9/5r3/5h3/9/3A1A3/5K3/2EC2E2 w - - 0 1"
        )
        incremental = search(
            Position.from_fen(position.fen()),
            3,
            evaluator=NNUEEvaluator(model),
        )
        rebuilt = search(
            Position.from_fen(position.fen()),
            3,
            evaluator=FullNNUEEvaluator(model),
        )

        self.assertEqual(incremental, rebuilt)

    def test_evaluation_contexts_and_weights_are_isolated(self):
        model = NNUEModel.random(23)
        evaluator = NNUEEvaluator(model)
        position = Position.from_fen(START_FEN)
        first = evaluator.new_context(position)
        second = evaluator.new_context(position)
        before = second.accumulators.copy()
        move = next(
            move
            for move in position.legal_moves()
            if position.piece_at(move.to_square) is None
        )

        first.push(move, None)

        np.testing.assert_array_equal(second.accumulators, before)
        with self.assertRaises(ValueError):
            model.feature_weights[0, 0] = 1.0

    def test_concurrent_searches_share_only_read_only_weights(self):
        model = NNUEModel.random(29)
        evaluator = NNUEEvaluator(model)
        fen = "5a3/3k5/3aR4/9/5r3/5h3/9/3A1A3/5K3/2EC2E2 w - - 0 1"
        expected = search(
            Position.from_fen(fen),
            2,
            evaluator=evaluator,
        )

        def run_search():
            return search(
                Position.from_fen(fen),
                2,
                evaluator=evaluator,
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda _: run_search(), range(2)))
        self.assertEqual(results, [expected, expected])


if __name__ == "__main__":
    unittest.main()
