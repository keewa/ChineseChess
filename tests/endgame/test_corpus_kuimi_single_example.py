import unittest

from chinese_chess.endgame.corpus import load_corpus, validate_corpus
from chinese_chess.paths import ENDGAME_CORPUS_DIR


class KuimiSingleExampleCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus(
            ENDGAME_CORPUS_DIR / "kuimi-single-example.json"
        )

    def test_chapter_is_complete_and_numbered(self):
        self.assertEqual(self.corpus.chapter, "1、单局例胜例和类")
        self.assertEqual(
            [case.number for case in self.corpus.cases],
            list(range(1, 27)),
        )

    def test_manifest_positions_and_mainlines_are_legal(self):
        self.assertEqual(validate_corpus(self.corpus), ())
        sides = [case.initial_fen.split()[1] for case in self.corpus.cases]
        self.assertTrue(all(side == "w" for side in sides))

    def test_source_results_are_recorded_without_changing_them(self):
        results = [case.book_result for case in self.corpus.cases]
        self.assertEqual(results.count("red"), 16)
        self.assertEqual(results.count("draw"), 10)
        self.assertEqual(results.count("black"), 0)


if __name__ == "__main__":
    unittest.main()
