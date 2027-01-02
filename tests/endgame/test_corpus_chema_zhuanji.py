import unittest

from chinese_chess.endgame.corpus import load_corpus, validate_corpus
from chinese_chess.paths import ENDGAME_CORPUS_DIR


class ChemmaZhuanjiCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus(
            ENDGAME_CORPUS_DIR / "chema-zhuanji.json"
        )

    def test_chapter_is_complete_and_numbered(self):
        self.assertEqual(self.corpus.work, "车马专集")
        self.assertEqual(
            [case.number for case in self.corpus.cases],
            list(range(1, 86)),
        )
        files = [case.file for case in self.corpus.cases]
        self.assertEqual(len(files), 85)
        self.assertNotIn("045车马对车兵.XQF", files)
        self.assertEqual(files[0], "001车马对车兵.XQF")
        self.assertEqual(files[-1], "086车马对车双兵.XQF")

    def test_manifest_positions_and_mainlines_are_legal(self):
        self.assertEqual(validate_corpus(self.corpus), ())

    def test_source_results_are_recorded_without_changing_them(self):
        results = [case.book_result for case in self.corpus.cases]
        self.assertEqual(results.count("red"), 82)
        self.assertEqual(results.count("draw"), 3)
        self.assertEqual(results.count("black"), 0)

    def test_manifest_marks_intentional_exclusions(self):
        self.assertTrue(self.corpus.partial_source)


if __name__ == "__main__":
    unittest.main()
