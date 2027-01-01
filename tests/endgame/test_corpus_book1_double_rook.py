import unittest

from chinese_chess.endgame.corpus import load_corpus, validate_corpus
from chinese_chess.paths import ENDGAME_CORPUS_DIR


class DoubleRookCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus(
            ENDGAME_CORPUS_DIR / "book1-double-rook.json"
        )

    def test_chapter_is_complete_and_numbered(self):
        self.assertEqual(self.corpus.chapter, "双车类（共14局）")
        self.assertEqual(
            [case.number for case in self.corpus.cases],
            list(range(287, 301)),
        )
        self.assertEqual(len(self.corpus.cases), 14)

    def test_manifest_positions_and_mainlines_are_legal(self):
        self.assertEqual(validate_corpus(self.corpus), ())

    def test_source_results_are_recorded_without_changing_them(self):
        results = [case.book_result for case in self.corpus.cases]
        self.assertEqual(results.count("red"), 10)
        self.assertEqual(results.count("draw"), 4)
        self.assertEqual(results.count("black"), 0)


if __name__ == "__main__":
    unittest.main()
