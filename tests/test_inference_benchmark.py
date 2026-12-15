import unittest

import numpy as np

from chinese_chess.inference_benchmark import (
    FEATURE_COUNT,
    InferencePrototype,
    measure_inference_cost,
    perspective_feature,
)
from chinese_chess.position import Position, START_FEN


class InferenceBenchmarkTests(unittest.TestCase):
    def test_prototype_feature_ids_fit_the_proposed_storage_width(self):
        ids = [
            perspective_feature(perspective, piece, square)
            for perspective in range(2)
            for piece in range(14)
            for square in range(90)
        ]

        self.assertEqual(FEATURE_COUNT, 2520)
        self.assertEqual(min(ids), 0)
        self.assertEqual(max(ids), FEATURE_COUNT - 1)
        self.assertLess(max(ids), 2**15)

    def test_quiet_and_capture_updates_reverse_exactly(self):
        position = Position.from_fen(START_FEN)
        prototype = InferencePrototype()
        prototype.reset(position)
        before = prototype.accumulators.copy()
        quiet = next(
            move
            for move in position.legal_moves()
            if position.piece_at(move.to_square) is None
        )

        prototype.apply_move(quiet, None)
        prototype.apply_move(quiet, None, reverse=True)

        np.testing.assert_allclose(prototype.accumulators, before, atol=1e-6)

        capture_position = Position.from_fen(
            "CRH1k1e2/3ca4/4ea3/9/2hr5/9/9/4E4/4A4/4KA3 w - - 0 1"
        )
        prototype.reset(capture_position)
        before = prototype.accumulators.copy()
        capture = next(
            move
            for move in capture_position.legal_moves()
            if capture_position.piece_at(move.to_square) is not None
        )
        captured = capture_position.piece_at(capture.to_square)

        prototype.apply_move(capture, captured)
        prototype.apply_move(capture, captured, reverse=True)

        np.testing.assert_allclose(prototype.accumulators, before, atol=1e-6)

    def test_cost_measurement_returns_a_positive_per_node_time(self):
        cost = measure_inference_cost(
            "quiet",
            iterations=20,
            repeats=1,
        )

        self.assertEqual(cost.iterations, 20)
        self.assertGreater(cost.nanoseconds_per_node, 0.0)


if __name__ == "__main__":
    unittest.main()
