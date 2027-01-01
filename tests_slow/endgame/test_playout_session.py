import unittest

from chinese_chess.core.evaluation import BASELINE_EVALUATOR
from chinese_chess.core.layout import RED
from chinese_chess.core.position import Position
from chinese_chess.core.rules import (
    GAME_REPETITION_LIMIT,
    RuleHistory,
    judge_simplified_rules,
)
from chinese_chess.endgame.corpus import load_all_corpora
from chinese_chess.nnue import NNUEEvaluator, load_model
from chinese_chess.paths import DEFAULT_NNUE_MODEL
from chinese_chess.search import MATE_POLICY_FIRST, Searcher
from chinese_chess.search.native_backend import native_search_available


def play_session(case, evaluator, threads):
    position = Position.from_fen(case.initial_fen)
    history = RuleHistory(position)
    searcher = Searcher(
        evaluator=evaluator,
        backend="native",
        threads=threads,
    )
    winner = None
    for _ in range(400):
        if not position.legal_moves():
            winner = "black" if position.side == RED else "red"
            break
        result = searcher.search(
            position,
            8,
            rule_history=history,
            mate_policy=MATE_POLICY_FIRST,
            active_transposition_size_log=18,
        )
        move = result.best_move
        if move is None:
            winner = "black" if position.side == RED else "red"
            break
        captured = position.piece_at(move.to_square)
        position.push(move)
        history.record_move(position, move, captured)
        decision = judge_simplified_rules(
            position,
            history,
            GAME_REPETITION_LIMIT,
        )
        if decision is not None:
            winner = (
                None
                if decision.loser is None
                else ("black" if decision.loser == RED else "red")
            )
            break
    return winner


@unittest.skipUnless(native_search_available(), "native backend unavailable")
class PersistentSessionPlayoutTests(unittest.TestCase):
    def _verify(self, evaluator, threads):
        for corpus in load_all_corpora():
            for case in corpus.cases:
                with self.subTest(
                    game=case.number,
                    threads=threads,
                ):
                    winner = play_session(case, evaluator, threads)
                    if case.book_result == "draw":
                        self.assertIsNone(winner)
                    else:
                        self.assertEqual(winner, case.book_result)

    def test_baseline_persistent_session_for_two_to_four_threads(self):
        for threads in (2, 3, 4):
            with self.subTest(threads=threads):
                self._verify(BASELINE_EVALUATOR, threads)

    def test_current_nnue_persistent_session_for_two_to_four_threads(self):
        if not DEFAULT_NNUE_MODEL.is_file():
            self.skipTest("current NNUE model unavailable")
        evaluator = NNUEEvaluator(load_model(DEFAULT_NNUE_MODEL))
        for threads in (2, 3, 4):
            with self.subTest(threads=threads):
                self._verify(evaluator, threads)


if __name__ == "__main__":
    unittest.main()
