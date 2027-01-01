import unittest

from chinese_chess.endgame.corpus import load_corpus, validate_corpus
from chinese_chess.paths import ENDGAME_CORPUS_DIR


class CannonPawnCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus(ENDGAME_CORPUS_DIR / "book1-cannon-pawn.json")

    def test_chapter_is_complete_and_numbered(self):
        self.assertEqual(self.corpus.chapter, "炮兵类（共32局）")
        self.assertEqual(
            [case.number for case in self.corpus.cases],
            list(range(88, 120)),
        )
        self.assertEqual(len(self.corpus.cases), 32)

    def test_manifest_positions_and_mainlines_are_legal(self):
        self.assertEqual(validate_corpus(self.corpus), ())

    def test_source_results_are_recorded_without_changing_them(self):
        results = [case.book_result for case in self.corpus.cases]
        self.assertEqual(results.count("red"), 28)
        self.assertEqual(results.count("draw"), 4)

    def test_selected_moves_cover_the_needed_book_lines(self):
        self.assertEqual(
            sum(len(case.selected_moves) for case in self.corpus.cases),
            618,
        )


if __name__ == "__main__":
    unittest.main()
