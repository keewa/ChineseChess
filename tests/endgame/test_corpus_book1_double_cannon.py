import unittest

from chinese_chess.endgame.corpus import load_corpus, validate_corpus
from chinese_chess.paths import ENDGAME_CORPUS_DIR


class DoubleCannonCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus(
            ENDGAME_CORPUS_DIR / "book1-double-cannon.json"
        )

    def test_chapter_is_complete_and_numbered(self):
        self.assertEqual(self.corpus.chapter, "双炮类（共10局）")
        self.assertEqual(
            [case.number for case in self.corpus.cases],
            list(range(120, 130)),
        )
        self.assertEqual(len(self.corpus.cases), 10)

    def test_manifest_positions_and_mainlines_are_legal(self):
        self.assertEqual(validate_corpus(self.corpus), ())

    def test_source_results_are_recorded_without_changing_them(self):
        results = [case.book_result for case in self.corpus.cases]
        self.assertEqual(results.count("red"), 8)
        self.assertEqual(results.count("draw"), 2)

    def test_guided_mainlines_match_the_known_gaps(self):
        guided = {
            case.number
            for case in self.corpus.cases
            if case.guide_mainline
        }
        self.assertEqual(guided, {120, 121, 123, 124, 125, 126, 127, 129})


if __name__ == "__main__":
    unittest.main()
