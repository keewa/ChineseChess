import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from chinese_chess.core.layout import RED
from chinese_chess.core.position import Position
from chinese_chess.endgame import strategy_cards
from chinese_chess.endgame.corpus import Corpus, CorpusCase, load_all_corpora
from chinese_chess.endgame.strategy_card_gen import (
    _supplementary_cards,
    corpus_guide_cards,
    encode_cards,
    overlay_cards,
)
from chinese_chess.endgame.suite import mirror_fen
from chinese_chess.paths import ENDGAME_CORPUS_DIR, ENDGAME_SUPPLEMENTS_DIR


TWO_PAWNS_WIN = "4k4/2P1a4/4b4/3P5/6b2/9/9/9/9/4K4 w - - 0 1"


class StrategyCardTests(unittest.TestCase):
    def test_every_card_has_a_result_and_legal_move(self):
        table = strategy_cards.cards()
        self.assertTrue(table)
        self.assertIn(strategy_cards.WIN, {card.result for card in table.values()})
        self.assertIn(strategy_cards.DRAW, {card.result for card in table.values()})
        for (board, side), card in table.items():
            source, target = card.move
            fen = "{} {} - - 0 1".format(board, "w" if side == 0 else "b")
            position = Position.from_fen(fen)
            moves = {
                (move.from_square, move.to_square)
                for move in position.legal_moves()
            }
            with self.subTest(fen=fen, move=(source, target)):
                self.assertIn(
                    card.result,
                    (
                        strategy_cards.LOSS,
                        strategy_cards.DRAW,
                        strategy_cards.WIN,
                    ),
                )
                self.assertIn((source, target), moves)

    def test_cards_apply_move_and_result_to_both_colors(self):
        red = Position.from_fen(TWO_PAWNS_WIN)
        black = Position.from_fen(mirror_fen(TWO_PAWNS_WIN))
        red_entry = strategy_cards.card(red)
        black_entry = strategy_cards.card(black)
        self.assertIsNotNone(red_entry)
        self.assertIsNotNone(black_entry)
        red_move, red_result = red_entry
        black_move, black_result = black_entry

        def flip(square):
            return (9 - square // 9) * 9 + square % 9

        self.assertEqual(black_move.from_square, flip(red_move.from_square))
        self.assertEqual(black_move.to_square, flip(red_move.to_square))
        self.assertEqual(black_result, red_result)
        self.assertEqual(red_result, strategy_cards.WIN)

    def test_unknown_position_does_not_claim_a_move(self):
        initial = Position.from_fen(
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"
        )
        self.assertIsNone(strategy_cards.card(initial))
        self.assertIsNone(strategy_cards.card_move(initial))

    def test_card_encoding_preserves_move_and_result(self):
        table = strategy_cards.cards()
        entries = dict(list(table.items())[:20])
        encoded = encode_cards(entries)
        self.assertEqual(strategy_cards.decode_cards(encoded), entries)

    def test_supplementary_cards_are_included_in_the_distributed_table(self):
        supplements = _supplementary_cards()
        self.assertTrue(supplements)
        table = strategy_cards.cards()
        for key, card in supplements.items():
            with self.subTest(key=key):
                self.assertEqual(table.get(key), card)

    def test_supplement_fragments_are_scoped_to_corpora(self):
        manifest_names = {
            path.stem for path in ENDGAME_CORPUS_DIR.glob("*.json")
        }
        fragment_names = {
            path.stem for path in ENDGAME_SUPPLEMENTS_DIR.glob("*.json")
        }
        self.assertIn("_common", fragment_names)
        self.assertNotIn("_common", manifest_names)
        self.assertEqual(
            fragment_names - {"_common"} - manifest_names,
            set(),
        )

    def test_supplements_conflicting_across_fragments_are_rejected(self):
        position = Position.from_fen(TWO_PAWNS_WIN)
        moves = position.legal_moves()
        self.assertGreaterEqual(len(moves), 2)
        entries = [
            {
                "fen": position.fen(),
                "move": moves[0].coordinate(),
                "result": strategy_cards.WIN,
            },
            {
                "fen": position.fen(),
                "move": moves[1].coordinate(),
                "result": strategy_cards.WIN,
            },
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, entry in zip(("one.json", "two.json"), entries):
                (root / name).write_text(
                    json.dumps([entry], ensure_ascii=False),
                    encoding="utf-8",
                )
            with self.assertRaisesRegex(
                ValueError,
                "conflicting strategy card supplements",
            ):
                _supplementary_cards(root)

    def test_corpus_selected_moves_match_the_distributed_table(self):
        for corpus in load_all_corpora():
            for case in corpus.cases:
                for selected in case.selected_moves:
                    position = Position.from_fen(selected.fen)
                    if case.book_result == "draw":
                        expected_result = strategy_cards.DRAW
                    elif (case.book_result == "red") == (
                        position.side == RED
                    ):
                        expected_result = strategy_cards.WIN
                    else:
                        expected_result = strategy_cards.LOSS
                    with self.subTest(
                        corpus=corpus.identifier,
                        case=case.number,
                        fen=selected.fen,
                    ):
                        entry = strategy_cards.card(position)
                        self.assertIsNotNone(entry)
                        move, result = entry
                        self.assertEqual(move.coordinate(), selected.move)
                        self.assertEqual(result, expected_result)

    def test_guide_mainline_expands_both_sides_with_book_results(self):
        case = CorpusCase(
            number=1,
            title="第1局 测试",
            file="第1局 测试.XQF",
            sha256="0" * 64,
            book_result="red",
            initial_fen="4k4/9/9/4P4/9/9/9/9/9/4K4 w - - 0 1",
            mainline=("e6e7", "e9d9"),
            move_tree_nodes=2,
            guide_mainline=True,
        )
        corpus = Corpus(
            identifier="test",
            work="测试",
            edition="第一集",
            chapter="测试",
            repository="https://example.invalid",
            commit="abc123",
            source_directory="测试",
            cases=(case,),
        )
        guided = corpus_guide_cards(corpus)
        self.assertEqual(len(guided), 2)
        self.assertEqual(
            {card.result for card in guided.values()},
            {strategy_cards.WIN, strategy_cards.LOSS},
        )
        draw = corpus_guide_cards(
            replace(corpus, cases=(replace(case, book_result="draw"),))
        )
        self.assertEqual(
            {card.result for card in draw.values()},
            {strategy_cards.DRAW},
        )

    def test_overlay_preserves_base_cards_and_adds_book_choices(self):
        base = {
            ("9/9/9/9/9/9/9/9/9/9", 0): strategy_cards.Card((0, 1), 0)
        }
        overlaid = overlay_cards(base)
        self.assertEqual(overlaid[("9/9/9/9/9/9/9/9/9/9", 0)], base[
            ("9/9/9/9/9/9/9/9/9/9", 0)
        ])
        self.assertGreater(len(overlaid), len(base))

    def test_overlay_reproduces_current_distribution(self):
        table = strategy_cards.cards()
        self.assertEqual(overlay_cards(table), table)


if __name__ == "__main__":
    unittest.main()
