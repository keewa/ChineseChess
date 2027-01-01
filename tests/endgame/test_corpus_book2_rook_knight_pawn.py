import unittest

from chinese_chess.endgame.corpus import load_corpus, validate_corpus
from chinese_chess.paths import ENDGAME_CORPUS_DIR


class RookKnightPawnBook2CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus(
            ENDGAME_CORPUS_DIR / "book2-rook-knight-pawn.json"
        )

    def test_chapter_is_complete_and_numbered(self):
        self.assertEqual(self.corpus.chapter, "车马兵类（共22局）")
        self.assertEqual(
            [case.number for case in self.corpus.cases],
            list(range(217, 239)),
        )
        self.assertEqual(len(self.corpus.cases), 22)

    def test_manifest_positions_and_mainlines_are_legal(self):
        self.assertEqual(validate_corpus(self.corpus), ())

    def test_source_results_are_recorded_without_changing_them(self):
        results = [case.book_result for case in self.corpus.cases]
        self.assertEqual(results.count("red"), 16)
        self.assertEqual(results.count("draw"), 6)
        self.assertEqual(results.count("black"), 0)


if __name__ == "__main__":
    unittest.main()
