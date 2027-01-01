import unittest

from chinese_chess.endgame.corpus import load_corpus, validate_corpus
from chinese_chess.paths import ENDGAME_CORPUS_DIR


class RookPawnCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus(
            ENDGAME_CORPUS_DIR / "book1-rook-pawn.json"
        )

    def test_chapter_is_complete_and_numbered(self):
        self.assertEqual(self.corpus.chapter, "车兵类（共48局）")
        self.assertEqual(
            [case.number for case in self.corpus.cases],
            list(range(199, 247)),
        )
        self.assertEqual(len(self.corpus.cases), 48)

    def test_manifest_positions_and_mainlines_are_legal(self):
        self.assertEqual(validate_corpus(self.corpus), ())

    def test_source_results_are_recorded_without_changing_them(self):
        results = [case.book_result for case in self.corpus.cases]
        self.assertEqual(results.count("red"), 38)
        self.assertEqual(results.count("draw"), 10)


if __name__ == "__main__":
    unittest.main()
