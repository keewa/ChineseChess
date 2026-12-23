import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from chinese_chess.layout import iter_bits
from chinese_chess.nnue import (
    FEATURE_VERSION,
    NNUEEvaluator,
    NNUEModel,
    RELATION_FEATURES_PER_PERSPECTIVE,
    RELATION_WITH_TARGET_FEATURES_PER_PERSPECTIVE,
    load_model,
    save_model,
)
from chinese_chess.nnue.training import (
    TrainingCheckpoint,
    TrainingSession,
    _zero_gradients,
    accumulate_sample_gradients,
    dataset_fingerprints,
    load_checkpoint,
    main,
    save_checkpoint,
    train_model,
)
from chinese_chess.position import Position, START_FEN
from chinese_chess.training_data import (
    TrainingSample,
    write_training_data,
)


def training_sample(search_score=500, outcome=1, opening="opening-a"):
    return TrainingSample(
        Position.from_fen(START_FEN),
        outcome,
        search_score,
        4,
        100,
        0,
        1,
        2,
        opening,
        opening + "-game",
    )


def horizontally_mirrored_position(position):
    mirrored_pieces = [0] * len(position.pieces)
    for piece, mask in enumerate(position.pieces):
        for square_index in iter_bits(mask):
            row, col = divmod(square_index, 9)
            mirrored_pieces[piece] |= 1 << (row * 9 + 8 - col)
    return Position(mirrored_pieces, position.side)


class NNUETrainingTests(unittest.TestCase):
    def test_custom_widths_train_and_round_trip(self):
        model = NNUEModel.random(
            19,
            hidden1_width=24,
            hidden2_width=40,
            feature_width=256,
        )
        history = train_model(
            model,
            (training_sample(), training_sample(search_score=-200, outcome=-1)),
            (training_sample(),),
            epochs=2,
            learning_rate=0.001,
            seed=7,
        )
        self.assertEqual(len(history), 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            save_model(path, model)
            loaded = load_model(path)
        self.assertEqual(loaded.feature_version, FEATURE_VERSION)
        self.assertEqual(loaded.relation_features, 0)
        self.assertEqual(loaded.feature_width, 256)
        self.assertEqual(loaded.hidden1_width, 24)
        self.assertEqual(loaded.hidden2_width, 40)

    def test_mirror_positions_share_loss_and_gradients(self):
        model = NNUEModel.random(17)
        position = Position.from_fen(
            "3a1k3/3a5/9/5p3/2R6/9/1N7/6r2/9/3A1K3 w - - 0 1"
        )
        original = training_sample()._replace(position=position)
        mirrored = original._replace(
            position=horizontally_mirrored_position(position)
        )
        first = _zero_gradients(model)
        second = _zero_gradients(model)
        first_loss = accumulate_sample_gradients(model, original, first)
        second_loss = accumulate_sample_gradients(model, mirrored, second)
        self.assertAlmostEqual(first_loss, second_loss, places=7)
        for name in first:
            np.testing.assert_allclose(
                first[name],
                second[name],
                rtol=1e-6,
                atol=1e-6,
                err_msg=name,
            )

    def test_training_step_reduces_the_objective(self):
        model = NNUEModel.random(23)
        sample = training_sample()
        before = accumulate_sample_gradients(
            model,
            sample,
            _zero_gradients(model),
        )
        session = TrainingSession.new(model, 0.01, 3)
        for _ in range(20):
            gradients = _zero_gradients(model)
            accumulate_sample_gradients(model, sample, gradients)
            session.optimizer.step(model, gradients)
        after = accumulate_sample_gradients(
            model,
            sample,
            _zero_gradients(model),
        )
        self.assertLess(after, before)

    def test_relation_checkpoint_round_trip(self):
        model = NNUEModel.random(
            29,
            relation_features=RELATION_FEATURES_PER_PERSPECTIVE,
        )
        session = TrainingSession.new(model, 0.001, 5)
        train = (training_sample(),)
        history = train_model(
            model,
            train,
            (training_sample(),),
            epochs=1,
            learning_rate=0.001,
            seed=5,
        )
        session.history = history
        session.completed_epoch = 1
        checkpoint = TrainingCheckpoint(
            session,
            1,
            32,
            0.001,
            5,
            dataset_fingerprints(()),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.npz"
            save_checkpoint(path, checkpoint)
            loaded = load_checkpoint(path)
        self.assertEqual(loaded.session.model.feature_version, FEATURE_VERSION)
        self.assertEqual(
            loaded.session.model.relation_features,
            RELATION_FEATURES_PER_PERSPECTIVE,
        )
        np.testing.assert_array_equal(
            loaded.session.model.feature_weights,
            model.feature_weights,
        )

    def test_saved_model_agrees_with_inference(self):
        position = Position.from_fen(START_FEN)
        model = NNUEModel.random(
            31,
            relation_features=RELATION_FEATURES_PER_PERSPECTIVE,
        )
        evaluator = NNUEEvaluator(model)
        expected = evaluator.new_context(position).score_for_side(position)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            save_model(path, model)
            loaded = load_model(path)
        actual = NNUEEvaluator(loaded).new_context(
            position
        ).score_for_side(position)
        self.assertEqual(actual, expected)

    def test_cli_trains_current_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.bin"
            validation_path = root / "validation.bin"
            write_training_data(
                train_path,
                (
                    training_sample(300, 1, "train-a"),
                    training_sample(-300, -1, "train-b"),
                ),
                {"dataset_role": "train"},
            )
            write_training_data(
                validation_path,
                (
                    training_sample(100, 1, "validation-a"),
                    training_sample(-100, -1, "validation-b"),
                ),
                {"dataset_role": "validation"},
            )
            output = root / "model.npz"
            with redirect_stdout(io.StringIO()):
                code = main(
                    [
                    "--data",
                    str(train_path),
                    "--validation-data",
                    str(validation_path),
                    "--output",
                    str(output),
                    "--epochs",
                    "1",
                    "--batch-size",
                    "2",
                    "--learning-rate",
                    "0.001",
                    "--seed",
                    "3",
                    ]
                )
            self.assertEqual(code, 0)
            model = load_model(output)
        self.assertEqual(model.feature_version, FEATURE_VERSION)
        self.assertEqual(model.relation_features, 0)
        self.assertEqual(model.feature_weights.shape[0], 692)

    def test_cli_adds_zero_relation_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initial = root / "initial.npz"
            save_model(initial, NNUEModel.random(37))
            train_path = root / "train.bin"
            validation_path = root / "validation.bin"
            write_training_data(
                train_path,
                (training_sample(),),
                {"dataset_role": "train"},
            )
            write_training_data(
                validation_path,
                (
                    training_sample(opening="validation-a"),
                    training_sample(opening="validation-b"),
                ),
                {"dataset_role": "validation"},
            )
            checkpoint = root / "checkpoint.npz"
            output = root / "model.npz"
            with redirect_stdout(io.StringIO()):
                code = main(
                    [
                    "--data",
                    str(train_path),
                    "--validation-data",
                    str(validation_path),
                    "--initial-model",
                    str(initial),
                    "--initialize-relation-features",
                    "--checkpoint",
                    str(checkpoint),
                    "--output",
                    str(output),
                    "--epochs",
                    "1",
                    "--batch-size",
                    "1",
                    "--learning-rate",
                    "0.001",
                    "--seed",
                    "3",
                    ]
                )
            self.assertEqual(code, 0)
            model = load_model(output)
        self.assertEqual(
            model.relation_features,
            RELATION_FEATURES_PER_PERSPECTIVE,
        )
        self.assertEqual(model.feature_weights.shape[0], 704)

    def test_cli_appends_zero_target_relation_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initial = root / "initial.npz"
            save_model(
                initial,
                NNUEModel.random(
                    38,
                    relation_features=(
                        RELATION_FEATURES_PER_PERSPECTIVE
                    ),
                ),
            )
            train_path = root / "train.bin"
            validation_path = root / "validation.bin"
            write_training_data(
                train_path,
                (training_sample(),),
                {"dataset_role": "train"},
            )
            write_training_data(
                validation_path,
                (
                    training_sample(opening="validation-a"),
                    training_sample(opening="validation-b"),
                ),
                {"dataset_role": "validation"},
            )
            output = root / "model.npz"
            with redirect_stdout(io.StringIO()):
                code = main(
                    [
                        "--data",
                        str(train_path),
                        "--validation-data",
                        str(validation_path),
                        "--initial-model",
                        str(initial),
                        "--initialize-relation-target-features",
                        "--output",
                        str(output),
                        "--epochs",
                        "1",
                        "--batch-size",
                        "1",
                        "--learning-rate",
                        "0.001",
                        "--seed",
                        "4",
                    ]
                )
            self.assertEqual(code, 0)
            model = load_model(output)
        self.assertEqual(
            model.relation_features,
            RELATION_WITH_TARGET_FEATURES_PER_PERSPECTIVE,
        )
        self.assertEqual(model.feature_weights.shape[0], 752)


if __name__ == "__main__":
    unittest.main()
