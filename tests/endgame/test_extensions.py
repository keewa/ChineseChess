import unittest

from chinese_chess.core.position import Position
from chinese_chess.endgame.corpus import load_corpus
from chinese_chess.endgame.extensions import required_depth_for_material, rules
from chinese_chess.endgame.suite import mirror_fen


class MaterialExtensionTests(unittest.TestCase):
    def test_rules_are_finite_positive_extensions(self):
        configured = rules()
        self.assertTrue(configured)
        for rule in configured:
            with self.subTest(rule=rule):
                self.assertEqual(rule.sides, tuple(sorted(rule.sides)))
                self.assertGreater(rule.minimum_depth, 0)
                self.assertLessEqual(rule.minimum_depth, 32)

    def test_configured_material_rules_work_for_both_colors(self):
        corpus = load_corpus()
        for number in (20, 24, 25, 26):
            case = next(case for case in corpus.cases if case.number == number)
            with self.subTest(case=case.title):
                self.assertEqual(
                    required_depth_for_material(Position.from_fen(case.initial_fen)),
                    9,
                )
                self.assertEqual(
                    required_depth_for_material(
                        Position.from_fen(mirror_fen(case.initial_fen))
                    ),
                    9,
                )

    def test_costly_or_redundant_material_classes_are_not_configured(self):
        corpus = load_corpus()
        for number in (22, 28):
            case = next(case for case in corpus.cases if case.number == number)
            with self.subTest(case=case.title):
                self.assertEqual(
                    required_depth_for_material(Position.from_fen(case.initial_fen)),
                    0,
                )

    def test_side_specific_rule_only_extends_the_configured_side(self):
        case = next(case for case in load_corpus().cases if case.number == 28)
        red_to_move = Position.from_fen(case.initial_fen)
        black_to_move = Position.from_fen(
            case.initial_fen.replace(" w ", " b ", 1)
        )
        self.assertEqual(required_depth_for_material(red_to_move), 0)
        self.assertEqual(required_depth_for_material(black_to_move), 9)
        mirrored_black = Position.from_fen(mirror_fen(black_to_move.fen()))
        self.assertEqual(required_depth_for_material(mirrored_black), 9)


class EffectiveDepthTests(unittest.TestCase):
    def test_configured_material_depth_is_a_floor_not_an_addition(self):
        from chinese_chess.search.searcher import _endgame_effective_depth

        position = Position.from_fen(
            "3k2b2/4a4/9/2P1P1P2/9/9/8c/9/9/4K4 w - - 0 1"
        )
        self.assertEqual(_endgame_effective_depth(position, 8), 8)
        self.assertEqual(
            _endgame_effective_depth(
                Position.from_fen(position.fen().replace(" w ", " b ", 1)),
                8,
            ),
            9,
        )
        self.assertEqual(
            _endgame_effective_depth(
                Position.from_fen(position.fen().replace(" w ", " b ", 1)),
                10,
            ),
            10,
        )

    def test_generic_small_endgame_floor_does_not_stack_above_ten(self):
        from chinese_chess.search.searcher import _endgame_effective_depth

        position = Position.from_fen(
            "4k4/4a4/4P4/9/9/9/9/9/9/5K3 w - - 0 1"
        )
        self.assertEqual(_endgame_effective_depth(position, 8), 12)
        self.assertEqual(_endgame_effective_depth(position, 10), 12)
        self.assertEqual(_endgame_effective_depth(position, 14), 14)


if __name__ == "__main__":
    unittest.main()
