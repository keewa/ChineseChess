import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from chinese_chess.layout import (
    PIECES_PER_SIDE,
    RED,
    ROOK,
    iter_bits,
)
from chinese_chess.nnue import (
    BUCKET_FEATURE_VERSION,
    COMPACT_CONDITIONED_FEATURE_VERSION,
    COMPACT_FEATURE_VERSION,
    MIRROR_FEATURE_VERSION,
    NNUEEvaluator,
    NNUEModel,
    ROOK_BUCKET_FEATURE_VERSION,
    load_model,
    save_model,
)
from chinese_chess.nnue.evaluator import NNUE_SCORE_LIMIT
from chinese_chess.nnue.features import (
    COMPACT_TO_FULL_FEATURE_INDICES,
    active_features,
    conditioning_values,
    feature_count_for_version,
    full_accumulators,
)
from chinese_chess.nnue.training import (
    TrainingCheckpoint,
    TrainingSession,
    _zero_gradients,
    accumulate_sample_gradients,
    dataset_fingerprints,
    evaluate_samples,
    initialize_compact_from_full_model,
    initialize_conditioning_from_flat_model,
    initialize_rook_buckets_from_compact_model,
    load_checkpoint,
    load_training_datasets,
    loss_and_output_gradient,
    main,
    run_training_session,
    save_checkpoint,
    train_model,
    validate_dataset_fingerprints,
)
from chinese_chess.position import Position, START_FEN
from chinese_chess.training_data import (
    TrainingDataReader,
    TrainingSample,
    write_training_data,
)


def dataset_metadata(role):
    return {"dataset_role": role}


def training_sample(search_score=500, outcome=1):
    return TrainingSample(
        Position.from_fen(START_FEN),
        outcome,
        search_score,
        3,
        100,
        0,
        1,
        2,
        "opening-a",
        "game-a",
    )


def horizontally_mirrored_position(position):
    mirrored_pieces = [0] * len(position.pieces)
    for piece, mask in enumerate(position.pieces):
        for square_index in iter_bits(mask):
            row, col = divmod(square_index, 9)
            mirrored_pieces[piece] |= 1 << (row * 9 + 8 - col)
    return Position(mirrored_pieces, position.side)


def objective(model, sample):
    accumulators = full_accumulators(
        model.feature_weights,
        sample.position,
    )
    score = model.score(accumulators, sample.position.side)
    return loss_and_output_gradient(
        score,
        sample.outcome,
        sample.search_score,
    )[0]


class NNUETrainingTests(unittest.TestCase):
    def test_custom_hidden_widths_roundtrip_and_train(self):
        sample = training_sample()
        model = NNUEModel.random(
            19,
            hidden1_width=24,
            hidden2_width=40,
            feature_width=256,
        )
        self.assertEqual(model.feature_width, 256)
        self.assertEqual(model.input_width, 512)
        self.assertEqual(model.hidden1_width, 24)
        self.assertEqual(model.hidden2_width, 40)
        train_model(
            model,
            [sample],
            epochs=1,
            batch_size=1,
            learning_rate=0.001,
        )
        accumulators = full_accumulators(
            model.feature_weights,
            sample.position,
        )
        forward = model.forward(accumulators, sample.position.side)
        self.assertEqual(forward.hidden1.shape, (24,))
        self.assertEqual(forward.hidden2.shape, (40,))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wide.npz"
            save_model(path, model)
            loaded = load_model(path)
        self.assertEqual(loaded.feature_width, 256)
        self.assertEqual(loaded.input_width, 512)
        self.assertEqual(loaded.hidden1_width, 24)
        self.assertEqual(loaded.hidden2_width, 40)
        self.assertEqual(
            loaded.fingerprint,
            NNUEModel(**model.parameters()).fingerprint,
        )

    def test_backpropagation_matches_finite_differences(self):
        model = NNUEModel.random(5)
        sample = training_sample()
        gradients = _zero_gradients(model)
        accumulate_sample_gradients(model, sample, gradients)
        feature_id = active_features(sample.position, RED)[0]
        checks = (
            ("feature_weights", (feature_id, 3)),
            ("hidden1_weights", (17, 4)),
            ("hidden1_bias", (4,)),
            ("hidden2_weights", (6, 9)),
            ("hidden2_bias", (9,)),
            ("output_weights", (11, 0)),
            ("output_bias", (0,)),
        )
        epsilon = 1.0e-2
        for name, index in checks:
            parameter = getattr(model, name)
            original = float(parameter[index])
            parameter[index] = original + epsilon
            plus = objective(model, sample)
            parameter[index] = original - epsilon
            minus = objective(model, sample)
            parameter[index] = original
            numerical = (plus - minus) / (2.0 * epsilon)
            analytical = float(gradients[name][index])
            self.assertAlmostEqual(
                analytical,
                numerical,
                delta=max(2.0e-4, abs(numerical) * 0.03),
                msg=name,
            )

    def test_mirror_positions_share_loss_and_gradients(self):
        model = NNUEModel.random(
            17,
            feature_version=MIRROR_FEATURE_VERSION,
        )
        position = Position.from_fen(
            "3a1k3/3a5/9/5p3/2R6/9/1N7/6r2/9/3A1K3 w - - 0 1"
        )
        original = training_sample()._replace(position=position)
        mirrored = original._replace(
            position=horizontally_mirrored_position(position)
        )
        first = _zero_gradients(model)
        second = _zero_gradients(model)

        first_loss = accumulate_sample_gradients(
            model,
            original,
            first,
        )
        second_loss = accumulate_sample_gradients(
            model,
            mirrored,
            second,
        )

        self.assertAlmostEqual(first_loss, second_loss, places=7)
        for name in first:
            np.testing.assert_allclose(
                first[name],
                second[name],
                rtol=1.0e-6,
                atol=1.0e-6,
                err_msg=name,
            )

    def test_conditioning_initialization_preserves_flat_model_scores(self):
        flat = NNUEModel.random(
            23,
            feature_version=MIRROR_FEATURE_VERSION,
        )
        conditioned = initialize_conditioning_from_flat_model(flat)
        self.assertEqual(
            conditioned.feature_version,
            BUCKET_FEATURE_VERSION,
        )
        np.testing.assert_array_equal(
            conditioned.feature_weights,
            flat.feature_weights,
        )
        np.testing.assert_array_equal(
            conditioned.hidden1_weights[:-2],
            flat.hidden1_weights,
        )
        np.testing.assert_array_equal(
            conditioned.hidden1_weights[-2:],
            np.zeros((2, flat.hidden1_width), dtype=np.float32),
        )
        for name in (
            "hidden1_bias",
            "hidden2_weights",
            "hidden2_bias",
            "output_weights",
            "output_bias",
        ):
            np.testing.assert_array_equal(
                getattr(conditioned, name),
                getattr(flat, name),
            )
        for fen in (
            START_FEN,
            "3a1k3/3a5/9/5p3/2R6/9/1N7/6r2/9/3A1K3 "
            "w - - 0 1",
        ):
            position = Position.from_fen(fen)
            flat_score = flat.score(
                full_accumulators(
                    flat.feature_weights,
                    position,
                    flat.feature_version,
                ),
                position.side,
            )
            conditioned_score = conditioned.score(
                full_accumulators(
                    conditioned.feature_weights,
                    position,
                    conditioned.feature_version,
                ),
                position.side,
                conditioning_values(
                    position,
                    position.side,
                    conditioned.feature_version,
                ),
            )
            self.assertEqual(conditioned_score, flat_score)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conditioned-checkpoint.npz"
            save_checkpoint(
                path,
                TrainingCheckpoint(
                    TrainingSession.new(conditioned, 0.001, 9),
                    1,
                    1,
                    0.001,
                    9,
                    (),
                ),
            )
            loaded = load_checkpoint(path)
        self.assertEqual(
            loaded.session.model.feature_version,
            BUCKET_FEATURE_VERSION,
        )
        np.testing.assert_array_equal(
            loaded.session.model.feature_weights,
            conditioned.feature_weights,
        )
        np.testing.assert_array_equal(
            loaded.session.model.hidden1_weights,
            conditioned.hidden1_weights,
        )

    def test_compact_initialization_preserves_legal_position_scores(self):
        self.assertEqual(
            feature_count_for_version(COMPACT_FEATURE_VERSION),
            692,
        )
        legal_positions = (
            START_FEN,
            "3k5/9/9/9/9/9/9/9/9/5K3 w - - 0 1",
        )
        for source_version, target_version in (
            (MIRROR_FEATURE_VERSION, COMPACT_FEATURE_VERSION),
            (
                BUCKET_FEATURE_VERSION,
                COMPACT_CONDITIONED_FEATURE_VERSION,
            ),
        ):
            with self.subTest(
                source=source_version,
                target=target_version,
            ):
                full = NNUEModel.random(
                    31,
                    feature_version=source_version,
                )
                compact = initialize_compact_from_full_model(full)
                self.assertEqual(
                    compact.feature_version,
                    target_version,
                )
                self.assertEqual(
                    compact.feature_weights.shape,
                    (
                        feature_count_for_version(target_version),
                        full.feature_width,
                    ),
                )
                for name in (
                    "hidden1_weights",
                    "hidden1_bias",
                    "hidden2_weights",
                    "hidden2_bias",
                    "output_weights",
                    "output_bias",
                ):
                    np.testing.assert_array_equal(
                        getattr(compact, name),
                        getattr(full, name),
                    )
                for fen in legal_positions:
                    position = Position.from_fen(fen)
                    full_accumulators_value = full_accumulators(
                        full.feature_weights,
                        position,
                        source_version,
                    )
                    compact_accumulators = full_accumulators(
                        compact.feature_weights,
                        position,
                        target_version,
                    )
                    np.testing.assert_array_equal(
                        compact_accumulators,
                        full_accumulators_value,
                    )
                    self.assertEqual(
                        compact.score(
                            compact_accumulators,
                            position.side,
                            conditioning_values(
                                position,
                                position.side,
                                target_version,
                            ),
                        ),
                        full.score(
                            full_accumulators_value,
                            position.side,
                            conditioning_values(
                                position,
                                position.side,
                                source_version,
                            ),
                        ),
                    )
                sample = training_sample()
                full_gradients = _zero_gradients(full)
                compact_gradients = _zero_gradients(compact)
                self.assertEqual(
                    accumulate_sample_gradients(
                        compact,
                        sample,
                        compact_gradients,
                    ),
                    accumulate_sample_gradients(
                        full,
                        sample,
                        full_gradients,
                    ),
                )
                retained_rows = np.asarray(
                    COMPACT_TO_FULL_FEATURE_INDICES,
                    dtype=np.intp,
                )
                np.testing.assert_array_equal(
                    compact_gradients["feature_weights"],
                    full_gradients["feature_weights"][retained_rows],
                )
                for name, gradient in compact_gradients.items():
                    if name != "feature_weights":
                        np.testing.assert_array_equal(
                            gradient,
                            full_gradients[name],
                        )

        flat = NNUEModel.random(
            37,
            feature_version=COMPACT_FEATURE_VERSION,
        )
        conditioned = initialize_conditioning_from_flat_model(flat)
        self.assertEqual(
            conditioned.feature_version,
            COMPACT_CONDITIONED_FEATURE_VERSION,
        )
        np.testing.assert_array_equal(
            conditioned.feature_weights,
            flat.feature_weights,
        )

    def test_rook_bucket_initialization_preserves_scores_and_gradients(self):
        compact = NNUEModel.random(
            41,
            feature_version=COMPACT_FEATURE_VERSION,
        )
        bucketed = initialize_rook_buckets_from_compact_model(compact)
        rows_per_block = compact.feature_weights.shape[0]
        self.assertEqual(
            bucketed.feature_version,
            ROOK_BUCKET_FEATURE_VERSION,
        )
        self.assertEqual(
            bucketed.feature_weights.shape,
            (2 * rows_per_block, compact.feature_width),
        )
        np.testing.assert_array_equal(
            bucketed.feature_weights[:rows_per_block],
            compact.feature_weights,
        )
        np.testing.assert_array_equal(
            bucketed.feature_weights[rows_per_block:],
            compact.feature_weights,
        )
        for name in (
            "hidden1_weights",
            "hidden1_bias",
            "hidden2_weights",
            "hidden2_bias",
            "output_weights",
            "output_bias",
        ):
            np.testing.assert_array_equal(
                getattr(bucketed, name),
                getattr(compact, name),
            )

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

        for position in positions:
            with self.subTest(fen=position.fen()):
                compact_accumulators = full_accumulators(
                    compact.feature_weights,
                    position,
                    COMPACT_FEATURE_VERSION,
                )
                bucket_accumulators = full_accumulators(
                    bucketed.feature_weights,
                    position,
                    ROOK_BUCKET_FEATURE_VERSION,
                )
                np.testing.assert_array_equal(
                    bucket_accumulators,
                    compact_accumulators,
                )
                self.assertEqual(
                    bucketed.score(
                        bucket_accumulators,
                        position.side,
                    ),
                    compact.score(
                        compact_accumulators,
                        position.side,
                    ),
                )

                sample = training_sample()._replace(position=position)
                compact_gradients = _zero_gradients(compact)
                bucket_gradients = _zero_gradients(bucketed)
                self.assertEqual(
                    accumulate_sample_gradients(
                        bucketed,
                        sample,
                        bucket_gradients,
                    ),
                    accumulate_sample_gradients(
                        compact,
                        sample,
                        compact_gradients,
                    ),
                )
                for name, gradient in compact_gradients.items():
                    if name == "feature_weights":
                        np.testing.assert_array_equal(
                            bucket_gradients[name][:rows_per_block]
                            + bucket_gradients[name][rows_per_block:],
                            gradient,
                        )
                    else:
                        np.testing.assert_array_equal(
                            bucket_gradients[name],
                            gradient,
                        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rook-checkpoint.npz"
            save_checkpoint(
                path,
                TrainingCheckpoint(
                    TrainingSession.new(bucketed, 0.001, 17),
                    1,
                    1,
                    0.001,
                    17,
                    (),
                ),
            )
            loaded = load_checkpoint(path)
        self.assertEqual(
            loaded.session.model.feature_version,
            ROOK_BUCKET_FEATURE_VERSION,
        )
        np.testing.assert_array_equal(
            loaded.session.model.feature_weights,
            bucketed.feature_weights,
        )

    def test_conditioning_input_rows_receive_gradients(self):
        model = NNUEModel.random(
            29,
            feature_version=BUCKET_FEATURE_VERSION,
        )
        sample = training_sample()._replace(
            position=Position.from_fen(
                "3a1k3/3a5/9/5p3/2R6/9/1N7/6r2/9/3A1K3 "
                "w - - 0 1"
            )
        )
        gradients = _zero_gradients(model)
        accumulate_sample_gradients(model, sample, gradients)
        context_gradient = gradients["hidden1_weights"][-2:]
        self.assertGreater(float(np.abs(context_gradient).sum()), 0.0)

    def test_training_step_reduces_the_objective(self):
        model = NNUEModel.random(7)
        sample = training_sample()
        before = evaluate_samples(model, [sample])["total_loss"]

        history = train_model(
            model,
            [sample],
            epochs=5,
            batch_size=1,
            learning_rate=0.005,
            seed=2,
        )
        after = evaluate_samples(model, [sample])["total_loss"]

        self.assertEqual(len(history), 5)
        self.assertLess(after, before)

    def test_zero_outcome_weight_uses_only_search_score(self):
        score = 123.0
        search_score = 500
        expected_loss = 0.25 * ((score - search_score) / 400.0) ** 2
        expected_gradient = 0.5 * (score - search_score) / (400.0 ** 2)
        for outcome in (-1, 0, 1):
            loss, gradient = loss_and_output_gradient(
                score,
                outcome,
                search_score,
                outcome_loss_weight=0.0,
            )
            self.assertAlmostEqual(loss, expected_loss)
            self.assertAlmostEqual(gradient, expected_gradient)

    def test_score_loss_weight_scales_search_score_term(self):
        score = 123.0
        search_score = 500
        difference = (score - search_score) / 400.0
        loss, gradient = loss_and_output_gradient(
            score,
            1,
            search_score,
            outcome_loss_weight=0.0,
            score_loss_weight=0.25,
        )
        self.assertAlmostEqual(loss, 0.5 * 0.25 * difference * difference)
        self.assertAlmostEqual(
            gradient,
            0.25 * difference / 400.0,
        )

        disabled_loss, disabled_gradient = loss_and_output_gradient(
            score,
            1,
            search_score,
            outcome_loss_weight=0.0,
            score_loss_weight=0.0,
        )
        self.assertEqual(disabled_loss, 0.0)
        self.assertEqual(disabled_gradient, 0.0)

    def test_draw_soft_target_uses_labeled_draws_only(self):
        score = 400.0
        margin = score / 400.0
        expected_loss = 0.5 * (
            np.logaddexp(0.0, -margin)
            + np.logaddexp(0.0, margin)
        )
        probability = 1.0 / (1.0 + np.exp(-margin))
        expected_gradient = (probability - 0.5) / 400.0

        loss, gradient = loss_and_output_gradient(
            score,
            0,
            1_000_000,
            outcome_loss_weight=1.0,
            draw_loss_weight=1.0,
            outcome_labeled=True,
        )
        self.assertAlmostEqual(loss, expected_loss)
        self.assertAlmostEqual(gradient, expected_gradient)

        unresolved_loss, unresolved_gradient = loss_and_output_gradient(
            score,
            0,
            1_000_000,
            outcome_loss_weight=1.0,
            draw_loss_weight=1.0,
            outcome_labeled=False,
        )
        self.assertEqual(unresolved_loss, 0.0)
        self.assertEqual(unresolved_gradient, 0.0)

        disabled_loss, disabled_gradient = loss_and_output_gradient(
            score,
            0,
            1_000_000,
            outcome_loss_weight=1.0,
            draw_loss_weight=0.0,
            outcome_labeled=True,
        )
        self.assertEqual(disabled_loss, 0.0)
        self.assertEqual(disabled_gradient, 0.0)

    def test_draw_loss_is_in_validation_metrics_only_for_labeled_draws(self):
        model = NNUEModel.random(23)
        draw = training_sample(1_000_000, 0)
        unresolved = training_sample(1_000_000, 0)._replace(
            outcome_labeled=False
        )
        metrics = evaluate_samples(
            model,
            [draw, unresolved],
            outcome_loss_weight=1.0,
            draw_loss_weight=1.0,
        )
        self.assertEqual(metrics["draw_samples"], 1)
        self.assertIsNotNone(metrics["draw_loss"])
        self.assertAlmostEqual(
            metrics["total_loss"],
            metrics["draw_loss"] * 0.5,
        )

    def test_early_stopping_keeps_the_best_epoch_immediately(self):
        train_sample = training_sample(300, 1)
        conflicting_validation = training_sample(-300, -1)
        session = TrainingSession.new(
            NNUEModel.random(17),
            learning_rate=0.01,
            seed=3,
        )

        history = run_training_session(
            session,
            [train_sample],
            [conflicting_validation],
            target_epochs=10,
            batch_size=1,
            patience=1,
        )

        self.assertLess(session.completed_epoch, 10)
        self.assertGreaterEqual(session.epochs_without_improvement, 1)
        self.assertEqual(
            session.best_validation_loss,
            min(
                record["validation"]["total_loss"]
                for record in history
            ),
        )
        self.assertEqual(
            history[session.best_epoch - 1]["epoch"],
            session.best_epoch,
        )

    def test_saved_model_agrees_between_training_and_inference(self):
        model = NNUEModel.random(11)
        sample = training_sample()
        train_model(
            model,
            [sample],
            epochs=2,
            batch_size=1,
            learning_rate=0.002,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            save_model(path, model)
            loaded = load_model(path)
            accumulators = full_accumulators(
                loaded.feature_weights,
                sample.position,
            )
            training_score = loaded.score(
                accumulators,
                sample.position.side,
            )
            served_score = NNUEEvaluator(loaded).new_context(
                sample.position
            ).score_for_side(sample.position)

            expected = max(
                -NNUE_SCORE_LIMIT,
                min(NNUE_SCORE_LIMIT, int(round(training_score))),
            )
            self.assertEqual(served_score, expected)

    def test_loader_keeps_train_and_validation_separate(self):
        sample = training_sample()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.bin"
            validation_path = root / "validation.bin"
            write_training_data(
                train_path,
                [sample],
                dataset_metadata("train"),
            )
            write_training_data(
                validation_path,
                [sample],
                dataset_metadata("validation"),
            )
            datasets = load_training_datasets(
                [train_path],
                [validation_path],
            )

            self.assertEqual(len(datasets.train), 1)
            self.assertEqual(len(datasets.validation), 1)
            self.assertEqual(
                TrainingDataReader(train_path).metadata["samples"],
                1,
            )

    def test_loader_rejects_missing_or_mismatched_dataset_role(self):
        sample = training_sample()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing = root / "missing.bin"
            train_path = root / "train.bin"
            validation_path = root / "validation.bin"
            write_training_data(missing, [sample], {})
            write_training_data(
                train_path,
                [sample],
                dataset_metadata("train"),
            )
            write_training_data(
                validation_path,
                [sample],
                dataset_metadata("validation"),
            )

            with self.assertRaisesRegex(ValueError, "dataset_role"):
                load_training_datasets([missing], [validation_path])
            with self.assertRaisesRegex(ValueError, "expected validation"):
                load_training_datasets([train_path], [train_path])

    def test_resumed_training_matches_uninterrupted_training(self):
        samples = [
            training_sample(300, 1),
            training_sample(-200, -1),
            training_sample(150, 1),
            training_sample(-400, -1),
        ]
        continuous = TrainingSession.new(
            NNUEModel.random(13),
            learning_rate=0.002,
            seed=5,
        )
        run_training_session(
            continuous,
            samples,
            samples,
            target_epochs=4,
            batch_size=2,
        )

        interrupted = TrainingSession.new(
            NNUEModel.random(13),
            learning_rate=0.002,
            seed=5,
        )
        run_training_session(
            interrupted,
            samples,
            samples,
            target_epochs=2,
            batch_size=2,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.checkpoint.npz"
            save_checkpoint(
                path,
                TrainingCheckpoint(
                    interrupted,
                    4,
                    2,
                    0.002,
                    5,
                    (),
                ),
            )
            loaded = load_checkpoint(path)
        run_training_session(
            loaded.session,
            samples,
            samples,
            target_epochs=4,
            batch_size=2,
        )

        for name in continuous.model.parameters():
            np.testing.assert_allclose(
                getattr(loaded.session.model, name),
                getattr(continuous.model, name),
                rtol=0.0,
                atol=1e-6,
            )
            np.testing.assert_allclose(
                loaded.session.optimizer.first_moment[name],
                continuous.optimizer.first_moment[name],
                rtol=0.0,
                atol=1e-9,
            )
            np.testing.assert_allclose(
                loaded.session.optimizer.second_moment[name],
                continuous.optimizer.second_moment[name],
                rtol=0.0,
                atol=1e-9,
            )
        self.assertEqual(
            loaded.session.optimizer.step_number,
            continuous.optimizer.step_number,
        )
        self.assertEqual(
            loaded.session.completed_epoch,
            continuous.completed_epoch,
        )
        self.assertEqual(
            loaded.session.random.bit_generator.state,
            continuous.random.bit_generator.state,
        )
        self.assertEqual(
            loaded.session.best_epoch,
            continuous.best_epoch,
        )
        self.assertEqual(
            loaded.session.best_validation_loss,
            min(
                record["validation"]["total_loss"]
                for record in continuous.history
            ),
        )
        for loaded_epoch, continuous_epoch in zip(
            loaded.session.history,
            continuous.history,
        ):
            self.assertAlmostEqual(
                loaded_epoch["validation"]["total_loss"],
                continuous_epoch["validation"]["total_loss"],
                delta=1e-6,
            )

    def test_checkpoint_is_atomic_on_replace_failure(self):
        session = TrainingSession.new(NNUEModel.random(2))
        checkpoint = TrainingCheckpoint(
            session,
            3,
            32,
            0.001,
            0,
            (),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.npz"
            save_checkpoint(path, checkpoint)
            previous = path.read_bytes()
            with patch(
                "chinese_chess.nnue.training.os.replace",
                side_effect=OSError("simulated failure"),
            ):
                with self.assertRaisesRegex(OSError, "simulated"):
                    save_checkpoint(path, checkpoint)

            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(
                list(Path(directory).glob(".training.npz.*.tmp")),
                [],
            )

    def test_dataset_hash_mismatch_reports_expected_and_actual(self):
        sample = training_sample()
        metadata = dataset_metadata("train")
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.bin"
            second = Path(directory) / "second.bin"
            write_training_data(first, [sample], metadata)
            write_training_data(second, [sample], metadata)
            expected = dataset_fingerprints([first])
            moved = dataset_fingerprints([second])
            validate_dataset_fingerprints(expected, moved)

            write_training_data(
                second,
                [sample._replace(search_score=600)],
                metadata,
            )
            actual = dataset_fingerprints([second])
            with self.assertRaisesRegex(
                ValueError,
                "expected sha256=.*got sha256=",
            ):
                validate_dataset_fingerprints(expected, actual)

    def test_cli_saves_periodically_and_resumes_with_best_model(self):
        train_sample = training_sample(300, 1)
        validation_sample = training_sample(-200, -1)._replace(
            opening_id="opening-validation",
            game_id="validation-game",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_path = root / "train.bin"
            validation_path = root / "validation.bin"
            checkpoint = root / "training.npz"
            output = root / "model.npz"
            best_output = root / "best.npz"
            write_training_data(
                data_path,
                [train_sample],
                dataset_metadata("train"),
            )
            write_training_data(
                validation_path,
                [validation_sample],
                dataset_metadata("validation"),
            )
            with redirect_stderr(io.StringIO()):
                formal_code = main(
                    [
                        "--data",
                        str(data_path),
                        "--validation-data",
                        str(validation_path),
                        "--output",
                        str(output),
                        "--epochs",
                        "1",
                    ]
                )
            self.assertEqual(formal_code, 2)
            with redirect_stdout(io.StringIO()):
                exit_code = main(
                    [
                        "--data",
                        str(data_path),
                        "--validation-data",
                        str(validation_path),
                        "--checkpoint",
                        str(checkpoint),
                        "--output",
                        str(output),
                        "--best-output",
                        str(best_output),
                        "--epochs",
                        "2",
                        "--batch-size",
                        "1",
                        "--learning-rate",
                        "0.002",
                        "--seed",
                        "3",
                        "--outcome-loss-weight",
                        "0",
                        "--score-loss-weight",
                        "0.25",
                        "--save-every",
                        "1",
                        "--allow-small-validation",
                        "--patience",
                        "5",
                    ]
                )
            saved = load_checkpoint(checkpoint)
            self.assertEqual(exit_code, 0)
            self.assertEqual(saved.session.completed_epoch, 2)
            self.assertEqual(saved.session.optimizer.step_number, 2)
            self.assertEqual(saved.patience, 5)
            self.assertEqual(saved.session.outcome_loss_weight, 0.0)
            self.assertEqual(saved.session.score_loss_weight, 0.25)
            self.assertIsNotNone(saved.session.best_epoch)
            self.assertTrue(output.exists())
            self.assertTrue(best_output.exists())

            with redirect_stdout(io.StringIO()):
                resumed_code = main(
                    [
                        "--data",
                        str(data_path),
                        "--validation-data",
                        str(validation_path),
                        "--resume",
                        str(checkpoint),
                        "--output",
                        str(output),
                        "--best-output",
                        str(best_output),
                        "--epochs",
                        "3",
                        "--allow-small-validation",
                    ]
                )
            resumed = load_checkpoint(checkpoint)
            self.assertEqual(resumed_code, 0)
            self.assertEqual(resumed.session.completed_epoch, 3)
            self.assertEqual(resumed.session.optimizer.step_number, 3)
            self.assertEqual(resumed.patience, 5)
            self.assertEqual(resumed.session.outcome_loss_weight, 0.0)
            self.assertEqual(resumed.session.score_loss_weight, 0.25)

            with redirect_stderr(io.StringIO()):
                mismatch = main(
                    [
                        "--data",
                        str(data_path),
                        "--validation-data",
                        str(validation_path),
                        "--resume",
                        str(checkpoint),
                        "--output",
                        str(output),
                        "--epochs",
                        "4",
                        "--seed",
                        "99",
                        "--allow-small-validation",
                    ]
                )
            self.assertEqual(mismatch, 2)

            with redirect_stderr(io.StringIO()):
                weight_mismatch = main(
                    [
                        "--data",
                        str(data_path),
                        "--validation-data",
                        str(validation_path),
                        "--resume",
                        str(checkpoint),
                        "--output",
                        str(output),
                        "--outcome-loss-weight",
                        "1",
                        "--allow-small-validation",
                    ]
                )
            self.assertEqual(weight_mismatch, 2)

            with redirect_stderr(io.StringIO()):
                score_weight_mismatch = main(
                    [
                        "--data",
                        str(data_path),
                        "--validation-data",
                        str(validation_path),
                        "--resume",
                        str(checkpoint),
                        "--output",
                        str(output),
                        "--score-loss-weight",
                        "0.5",
                        "--allow-small-validation",
                    ]
                )
            self.assertEqual(score_weight_mismatch, 2)

    def test_cli_requires_explicit_feature_reinterpretation_for_old_model(self):
        sample = training_sample(300, 1)
        legacy = NNUEModel.random(47, feature_version=1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_path = root / "train.bin"
            validation_path = root / "validation.bin"
            initial_path = root / "legacy.npz"
            output = root / "current.npz"
            write_training_data(
                data_path,
                [sample],
                dataset_metadata("train"),
            )
            write_training_data(
                validation_path,
                [sample],
                dataset_metadata("validation"),
            )
            save_model(initial_path, legacy)
            base_args = [
                "--data",
                str(data_path),
                "--validation-data",
                str(validation_path),
                "--initial-model",
                str(initial_path),
                "--feature-version",
                str(MIRROR_FEATURE_VERSION),
                "--output",
                str(output),
                "--epochs",
                "1",
                "--batch-size",
                "1",
                "--learning-rate",
                "0.001",
                "--seed",
                "7",
                "--allow-small-validation",
            ]
            with redirect_stderr(io.StringIO()):
                rejected = main(base_args)
            self.assertEqual(rejected, 2)
            self.assertFalse(output.exists())

            with redirect_stdout(io.StringIO()):
                accepted = main(
                    [
                        *base_args,
                        "--reinterpret-initial-model-features",
                    ]
                )
            self.assertEqual(accepted, 0)
            self.assertEqual(
                load_model(output).feature_version,
                MIRROR_FEATURE_VERSION,
            )
            conditioned_output = root / "conditioned.npz"
            with redirect_stdout(io.StringIO()):
                conditioned_code = main(
                    [
                        "--data",
                        str(data_path),
                        "--validation-data",
                        str(validation_path),
                        "--initial-model",
                        str(output),
                        "--feature-version",
                        str(BUCKET_FEATURE_VERSION),
                        "--initialize-conditioning-from-flat-model",
                        "--output",
                        str(conditioned_output),
                        "--epochs",
                        "1",
                        "--batch-size",
                        "1",
                        "--learning-rate",
                        "0.001",
                        "--seed",
                        "7",
                        "--allow-small-validation",
                    ]
                )
            self.assertEqual(conditioned_code, 0)
            conditioned_model = load_model(conditioned_output)
            self.assertEqual(
                conditioned_model.feature_version,
                BUCKET_FEATURE_VERSION,
            )
            self.assertEqual(
                conditioned_model.feature_weights.shape[0],
                feature_count_for_version(BUCKET_FEATURE_VERSION),
            )
            self.assertEqual(conditioned_model.input_width, 258)
            compact_output = root / "compact.npz"
            with redirect_stdout(io.StringIO()):
                compact_code = main(
                    [
                        "--data",
                        str(data_path),
                        "--validation-data",
                        str(validation_path),
                        "--initial-model",
                        str(output),
                        "--feature-version",
                        str(COMPACT_FEATURE_VERSION),
                        "--output",
                        str(compact_output),
                        "--epochs",
                        "1",
                        "--batch-size",
                        "1",
                        "--learning-rate",
                        "0.001",
                        "--seed",
                        "7",
                        "--allow-small-validation",
                    ]
                )
            self.assertEqual(compact_code, 0)
            compact_model = load_model(compact_output)
            self.assertEqual(
                compact_model.feature_version,
                COMPACT_FEATURE_VERSION,
            )
            self.assertEqual(
                compact_model.feature_weights.shape[0],
                feature_count_for_version(COMPACT_FEATURE_VERSION),
            )

            compact_conditioned_output = (
                root / "compact-conditioned.npz"
            )
            with redirect_stdout(io.StringIO()):
                compact_conditioned_code = main(
                    [
                        "--data",
                        str(data_path),
                        "--validation-data",
                        str(validation_path),
                        "--initial-model",
                        str(conditioned_output),
                        "--feature-version",
                        str(COMPACT_CONDITIONED_FEATURE_VERSION),
                        "--initialize-compact-from-full-model",
                        "--output",
                        str(compact_conditioned_output),
                        "--epochs",
                        "1",
                        "--batch-size",
                        "1",
                        "--learning-rate",
                        "0.001",
                        "--seed",
                        "7",
                        "--allow-small-validation",
                    ]
                )
            self.assertEqual(compact_conditioned_code, 0)
            compact_conditioned_model = load_model(
                compact_conditioned_output
            )
            self.assertEqual(
                compact_conditioned_model.feature_version,
                COMPACT_CONDITIONED_FEATURE_VERSION,
            )
            self.assertEqual(
                compact_conditioned_model.feature_weights.shape[0],
                feature_count_for_version(
                    COMPACT_CONDITIONED_FEATURE_VERSION
                ),
            )
            self.assertEqual(compact_conditioned_model.input_width, 258)

            rook_bucket_output = root / "rook-buckets.npz"
            with redirect_stdout(io.StringIO()):
                rook_bucket_code = main(
                    [
                        "--data",
                        str(data_path),
                        "--validation-data",
                        str(validation_path),
                        "--initial-model",
                        str(compact_output),
                        "--feature-version",
                        str(ROOK_BUCKET_FEATURE_VERSION),
                        "--initialize-rook-buckets-from-compact-model",
                        "--output",
                        str(rook_bucket_output),
                        "--epochs",
                        "1",
                        "--batch-size",
                        "1",
                        "--learning-rate",
                        "0.001",
                        "--seed",
                        "7",
                        "--allow-small-validation",
                    ]
                )
            self.assertEqual(rook_bucket_code, 0)
            rook_bucket_model = load_model(rook_bucket_output)
            self.assertEqual(
                rook_bucket_model.feature_version,
                ROOK_BUCKET_FEATURE_VERSION,
            )
            self.assertEqual(
                rook_bucket_model.feature_weights.shape[0],
                feature_count_for_version(
                    ROOK_BUCKET_FEATURE_VERSION
                ),
            )
            self.assertEqual(rook_bucket_model.input_width, 256)

    def test_resume_matches_with_explicit_single_thread_blas(self):
        train_sample = training_sample(300, 1)
        validation_sample = training_sample(-200, -1)._replace(
            opening_id="opening-validation",
            game_id="validation-game",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_path = root / "train.bin"
            validation_path = root / "validation.bin"
            continuous_path = root / "continuous.npz"
            resumed_path = root / "resumed.npz"
            checkpoint_path = root / "training.npz"
            write_training_data(
                data_path,
                [train_sample],
                dataset_metadata("train"),
            )
            write_training_data(
                validation_path,
                [validation_sample],
                dataset_metadata("validation"),
            )
            environment = os.environ.copy()
            environment.update(
                {
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1",
                }
            )

            def run(*arguments):
                completed = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "chinese_chess.nnue.training",
                        "--data",
                        str(data_path),
                        "--validation-data",
                        str(validation_path),
                        "--allow-small-validation",
                        *arguments,
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    env=environment,
                    timeout=60,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                return json.loads(completed.stdout)

            continuous_log = run(
                "--output",
                str(continuous_path),
                "--epochs",
                "3",
                "--batch-size",
                "2",
                "--learning-rate",
                "0.002",
                "--seed",
                "11",
            )
            run(
                "--output",
                str(root / "first.npz"),
                "--checkpoint",
                str(checkpoint_path),
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--learning-rate",
                "0.002",
                "--seed",
                "11",
                "--save-every",
                "1",
            )
            resumed_log = run(
                "--resume",
                str(checkpoint_path),
                "--output",
                str(resumed_path),
                "--epochs",
                "3",
            )

            continuous = load_model(continuous_path)
            resumed = load_model(resumed_path)
            for name in continuous.parameters():
                np.testing.assert_allclose(
                    resumed.parameters()[name],
                    continuous.parameters()[name],
                    rtol=0.0,
                    atol=1e-6,
                )
            for first, second in zip(
                continuous_log["epochs"],
                resumed_log["epochs"],
            ):
                self.assertAlmostEqual(
                    first["train_post_epoch"]["total_loss"],
                    second["train_post_epoch"]["total_loss"],
                    delta=1e-6,
                )
                self.assertAlmostEqual(
                    first["validation"]["total_loss"],
                    second["validation"]["total_loss"],
                    delta=1e-6,
                )


if __name__ == "__main__":
    unittest.main()
