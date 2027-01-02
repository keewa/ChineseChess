import unittest

from chinese_chess.endgame.corpus import load_corpus, validate_corpus
from chinese_chess.paths import ENDGAME_CORPUS_DIR


class KuimiSeriesTacticsCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus(
            ENDGAME_CORPUS_DIR / "kuimi-series-tactics.json"
        )

    def test_chapter_is_complete_and_numbered(self):
        self.assertEqual(self.corpus.chapter, "4、复局巧胜巧和类")
        self.assertEqual(
            [case.number for case in self.corpus.cases],
            list(range(1, 24)),
        )

    def test_manifest_positions_and_mainlines_are_legal(self):
        self.assertEqual(validate_corpus(self.corpus), ())
        sides = [case.initial_fen.split()[1] for case in self.corpus.cases]
        self.assertEqual(sides.count("w"), 21)
        self.assertEqual(sides.count("b"), 2)

    def test_source_results_are_recorded_without_changing_them(self):
        results = [case.book_result for case in self.corpus.cases]
        self.assertEqual(results.count("red"), 15)
        self.assertEqual(results.count("draw"), 8)
        self.assertEqual(results.count("black"), 0)


if __name__ == "__main__":
    unittest.main()
