import unittest

from chinese_chess.search.benchmark import BENCHMARK_CASES
from chinese_chess.core.evaluation import (
    BASELINE_EVALUATOR,
    evaluate_for_side,
)
from chinese_chess.core.position import Position
from chinese_chess.search import native_search_available, search


class RecordingContext:
    def __init__(self):
        self.depth = 0
        self.maximum_depth = 0
        self.pushes = 0
        self.pops = 0
        self.scores = 0

    def score_for_side(self, position):
        self.scores += 1
        return evaluate_for_side(position)

    def push(self, move, captured):
        self.depth += 1
        self.pushes += 1
        self.maximum_depth = max(self.maximum_depth, self.depth)

    def pop(self):
        self.depth -= 1
        self.pops += 1
        if self.depth < 0:
            raise AssertionError("evaluation state was popped below its root")


class RecordingEvaluator:
    identifier = "recording_material"
    stateful = True

    def __init__(self):
        self.contexts = []

    def new_context(self, position):
        context = RecordingContext()
        self.contexts.append(context)
        return context


class EvaluationContractTests(unittest.TestCase):
    def test_baseline_context_matches_the_existing_evaluation(self):
        position = Position.from_fen(BENCHMARK_CASES[1].fen)
        context = BASELINE_EVALUATOR.new_context(position)

        self.assertEqual(
            context.score_for_side(position),
            evaluate_for_side(position),
        )
        self.assertEqual(BASELINE_EVALUATOR.identifier, "material_position_v2")

    def test_search_result_is_identical_with_a_stateful_evaluator(self):
        for case in BENCHMARK_CASES:
            with self.subTest(case=case.name):
                baseline = search(Position.from_fen(case.fen), case.depth)
                evaluator = RecordingEvaluator()
                recorded = search(
                    Position.from_fen(case.fen),
                    case.depth,
                    evaluator=evaluator,
                )

                self.assertEqual(recorded, baseline)
                self.assertEqual(len(evaluator.contexts), 1)
                context = evaluator.contexts[0]
                self.assertEqual(context.depth, 0)
                self.assertEqual(context.pushes, context.pops)
                self.assertGreater(context.maximum_depth, 0)
                self.assertGreater(context.scores, 0)

    def test_native_search_agrees_with_reference_on_horse_leg_mobility(self):
        if not native_search_available():
            self.skipTest("native search extension is not built")
        positions = (
            "4k4/9/9/9/9/4H4/9/9/9/4K4 w - - 0 1",
            "4k4/9/9/9/4p4/4H4/9/9/9/4K4 w - - 0 1",
        )
        for fen in positions:
            with self.subTest(fen=fen):
                python_result = search(
                    Position.from_fen(fen),
                    2,
                    backend="python",
                )
                native_result = search(
                    Position.from_fen(fen),
                    2,
                    backend="native",
                )
                self.assertEqual(native_result, python_result)

    def test_native_search_agrees_with_reference_on_rook_open_directions(self):
        if not native_search_available():
            self.skipTest("native search extension is not built")
        positions = (
            "5k3/9/9/9/4R4/9/9/9/9/3K5 w - - 0 1",
            "5k3/9/9/9/4RP3/9/9/9/9/3K5 w - - 0 1",
        )
        for fen in positions:
            with self.subTest(fen=fen):
                python_result = search(
                    Position.from_fen(fen),
                    2,
                    backend="python",
                )
                native_result = search(
                    Position.from_fen(fen),
                    2,
                    backend="native",
                )
                self.assertEqual(native_result, python_result)

    def test_native_search_agrees_with_reference_on_palace_blockers(self):
        if not native_search_available():
            self.skipTest("native search extension is not built")
        positions = (
            "4k4/9/9/9/9/9/9/9/4N4/4K4 w - - 0 1",
            "3rkc3/4n3p/9/9/9/9/9/9/9/4K4 b - - 0 1",
        )
        for fen in positions:
            with self.subTest(fen=fen):
                python_result = search(
                    Position.from_fen(fen),
                    2,
                    backend="python",
                )
                native_result = search(
                    Position.from_fen(fen),
                    2,
                    backend="native",
                )
                self.assertEqual(native_result, python_result)

    def test_native_search_agrees_with_reference_on_cannon_phase_adjustment(self):
        if not native_search_available():
            self.skipTest("native search extension is not built")
        positions = (
            "5k3/9/9/9/9/4C4/9/9/9/3K5 w - - 0 1",
            "5k3/9/9/9/r3C4/9/9/9/9/3K5 w - - 0 1",
        )
        for fen in positions:
            with self.subTest(fen=fen):
                python_result = search(
                    Position.from_fen(fen),
                    2,
                    backend="python",
                )
                native_result = search(
                    Position.from_fen(fen),
                    2,
                    backend="native",
                )
                self.assertEqual(native_result, python_result)

    def test_native_search_agrees_with_reference_on_pawn_phase(self):
        if not native_search_available():
            self.skipTest("native search extension is not built")
        positions = (
            "4k4/9/9/4P4/9/9/9/9/4p4/4K4 w - - 0 1",
            "3k5/9/9/2P1P4/9/9/9/4p4/9/3K5 w - - 0 1",
            "r3k3r/4P4/1N7/9/9/9/9/9/9/R3K3R w - - 0 1",
            "3k5/9/3p5/4P4/2P6/6p2/9/2R6/9/3K5 w - - 0 1",
            "2bakab2/9/3PPP3/9/9/9/9/9/9/4K4 w - - 0 1",
            "2baka3/3P1P3/9/9/9/9/9/9/9/4K4 w - - 0 1",
        )
        for fen in positions:
            with self.subTest(fen=fen):
                python_result = search(
                    Position.from_fen(fen),
                    3,
                    backend="python",
                )
                native_result = search(
                    Position.from_fen(fen),
                    3,
                    backend="native",
                )
                self.assertEqual(native_result, python_result)


if __name__ == "__main__":
    unittest.main()
