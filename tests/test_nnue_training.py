import tempfile
import unittest
from pathlib import Path

import numpy as np

from chinese_chess.layout import RED
from chinese_chess.nnue import NNUEEvaluator, NNUEModel, load_model, save_model
from chinese_chess.nnue.evaluator import NNUE_SCORE_LIMIT
from chinese_chess.nnue.features import active_features, full_accumulators
from chinese_chess.nnue.training import (
    _zero_gradients,
    accumulate_sample_gradients,
    evaluate_samples,
    load_split_datasets,
    loss_and_output_gradient,
    train_model,
)
from chinese_chess.position import Position, START_FEN
from chinese_chess.training_data import (
    TrainingDataReader,
    TrainingSample,
    write_training_data,
)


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

    def test_loader_keeps_the_fixed_opening_groups(self):
        sample = training_sample()
        metadata = {
            "opening_splits": {
                "opening-a": "validation",
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.bin"
            write_training_data(path, [sample], metadata)
            splits = load_split_datasets([path])

            self.assertEqual(len(splits.train), 0)
            self.assertEqual(len(splits.validation), 1)
            self.assertEqual(len(splits.test), 0)
            self.assertEqual(
                TrainingDataReader(path).metadata["samples"],
                1,
            )


if __name__ == "__main__":
    unittest.main()
