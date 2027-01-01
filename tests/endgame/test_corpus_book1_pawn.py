import unittest

from chinese_chess.endgame.corpus import load_corpus, validate_corpus
from chinese_chess.paths import ENDGAME_CORPUS_DIR


class PawnCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus()

    def test_chapter_is_complete_and_numbered(self):
        self.assertEqual(self.corpus.work, "象棋实用残局")
        self.assertEqual(self.corpus.edition, "第一集")
        self.assertEqual(len(self.corpus.cases), 28)
        self.assertEqual(
            [case.number for case in self.corpus.cases],
            list(range(1, 29)),
        )

    def test_manifest_positions_and_mainlines_are_legal(self):
        self.assertEqual(validate_corpus(self.corpus), ())

    def test_source_results_are_recorded_without_changing_them(self):
        results = [case.book_result for case in self.corpus.cases]
        self.assertEqual(results.count("red"), 19)
        self.assertEqual(results.count("draw"), 9)
        self.assertEqual(results.count("black"), 0)

    def test_selected_card_moves_come_from_the_manifest(self):
        selected = {
            case.number: tuple(
                (item.fen, item.move) for item in case.selected_moves
            )
            for case in self.corpus.cases
            if case.selected_moves
        }
        self.assertEqual(
            {number: len(items) for number, items in selected.items()},
            {22: 1, 25: 1, 27: 2},
        )


if __name__ == "__main__":
    unittest.main()
