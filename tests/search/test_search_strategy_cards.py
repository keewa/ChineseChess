import unittest

from chinese_chess.core.position import Position
from chinese_chess.core.rules import (
    NATURAL_LIMIT_PLIES,
    RuleHistory,
)
from chinese_chess.endgame import strategy_cards
from chinese_chess.endgame.suite import mirror_fen
from chinese_chess.search import Searcher, search
from chinese_chess.search import mate_distance
from chinese_chess.search.native_backend import (
    _load_native_backend,
    _native_strategy_cards,
    native_search_available,
)
from chinese_chess.search.python_backend import _search_python
from chinese_chess.search.results import (
    STRATEGY_LOSS_SCORE,
    STRATEGY_WIN_SCORE,
)
from chinese_chess.search.searcher import _search_impl


TWO_PAWNS_WIN = "4k4/2P1a4/4b4/3P5/6b2/9/9/9/9/4K4 w - - 0 1"
NO_CARD_PARENT = "1N7/3k5/9/9/9/9/9/9/9/3K5 w - - 0 1"


def expected_score(result):
    if result > 0:
        return STRATEGY_WIN_SCORE
    if result < 0:
        return STRATEGY_LOSS_SCORE
    return 0


class SearchStrategyCardTests(unittest.TestCase):
    def test_strategy_scores_stay_below_the_mate_range(self):
        self.assertIsNone(mate_distance(STRATEGY_WIN_SCORE))
        self.assertIsNone(mate_distance(STRATEGY_LOSS_SCORE))
        self.assertGreater(STRATEGY_WIN_SCORE, 0)
        self.assertLess(STRATEGY_LOSS_SCORE, 0)

    def test_root_card_returns_directly_for_all_thread_counts(self):
        position = Position.from_fen(TWO_PAWNS_WIN)
        entry = strategy_cards.card(position)
        self.assertIsNotNone(entry)
        card_move, card_result = entry
        for threads in (1, 2, 3, 4):
            with self.subTest(threads=threads):
                searcher = Searcher(backend="native", threads=threads)
                result = searcher.search(position, 8)
                self.assertEqual(result.best_move, card_move)
                self.assertEqual(result.score, expected_score(card_result))
                self.assertEqual(result.nodes, 0)
                self.assertEqual(result.principal_variation, (card_move,))

    def test_draw_card_returns_draw_without_searching(self):
        table = strategy_cards.cards()
        (board, side), entry = next(
            item for item in table.items() if item[1].result == 0
        )
        position = Position.from_fen(
            "{} {} - - 0 1".format(
                board,
                "w" if side == 0 else "b",
            )
        )
        result = search(position, 8, backend="native")
        self.assertEqual(result.best_move, strategy_cards.card_move(position))
        self.assertEqual(result.score, 0)
        self.assertEqual(result.nodes, 0)

    def test_inner_card_shortens_search_in_both_backends(self):
        position = Position.from_fen(NO_CARD_PARENT)
        self.assertIsNone(strategy_cards.card(position))
        backends = ["python"]
        if native_search_available():
            backends.append("native")
        for backend in backends:
            with self.subTest(backend=backend):
                without = _search_impl(
                    position,
                    6,
                    backend=backend,
                    use_strategy_cards=False,
                )
                with_cards = _search_impl(
                    position,
                    6,
                    backend=backend,
                    use_strategy_cards=True,
                )
                self.assertLess(with_cards.nodes, without.nodes)
                child = Position.from_fen(position.fen())
                child.push(with_cards.best_move)
                entry = strategy_cards.card(child)
                self.assertIsNotNone(entry)
                self.assertEqual(
                    with_cards.score,
                    -expected_score(entry[1]),
                )

    def test_card_move_that_reaches_natural_limit_returns_rule_draw(self):
        position = Position.from_fen(TWO_PAWNS_WIN)
        history = RuleHistory(position)
        history._capture_age = NATURAL_LIMIT_PLIES - 1
        card_move = strategy_cards.card_move(position)
        result = _search_impl(
            position,
            8,
            rule_history=history,
            backend="native",
        )
        self.assertEqual(result.best_move, card_move)
        self.assertEqual(result.score, 0)

        python_result = _search_python(
            position,
            1,
            rule_history=history,
            strategy_cards_enabled=True,
        )
        self.assertEqual(python_result.best_move, card_move)
        self.assertEqual(python_result.score, 0)

        if native_search_available():
            native = _load_native_backend()
            raw = native.search_native(
                position,
                1,
                history,
                strategy_cards=_native_strategy_cards(),
            )
            self.assertEqual(raw[0], card_move)
            self.assertEqual(raw[1], 0)

    def test_root_card_converts_with_color_mirror(self):
        red = Position.from_fen(TWO_PAWNS_WIN)
        black = Position.from_fen(mirror_fen(TWO_PAWNS_WIN))
        red_result = search(red, 8, backend="native")
        black_result = search(black, 8, backend="native")
        self.assertEqual(red_result.score, STRATEGY_WIN_SCORE)
        self.assertEqual(black_result.score, STRATEGY_WIN_SCORE)
        self.assertNotEqual(red_result.best_move, black_result.best_move)


if __name__ == "__main__":
    unittest.main()
