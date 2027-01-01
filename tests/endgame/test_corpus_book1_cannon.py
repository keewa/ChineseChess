import unittest

from chinese_chess.endgame.corpus import load_corpus, validate_corpus
from chinese_chess.paths import ENDGAME_CORPUS_DIR


class CannonCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus(ENDGAME_CORPUS_DIR / "book1-cannon.json")

    def test_chapter_is_complete_and_numbered(self):
        self.assertEqual(self.corpus.chapter, "炮类（共8局）")
        self.assertEqual(
            [case.number for case in self.corpus.cases],
            list(range(80, 88)),
        )
        self.assertEqual(len(self.corpus.cases), 8)

    def test_manifest_positions_and_mainlines_are_legal(self):
        self.assertEqual(validate_corpus(self.corpus), ())

    def test_source_results_are_recorded_without_changing_them(self):
        results = [case.book_result for case in self.corpus.cases]
        self.assertEqual(results.count("red"), 4)
        self.assertEqual(results.count("draw"), 4)

    def test_selected_moves_cover_the_needed_book_lines(self):
        selected = {
            case.number: len(case.selected_moves)
            for case in self.corpus.cases
            if case.selected_moves
        }
        self.assertEqual(
            selected,
            {81: 14, 82: 29, 83: 14, 86: 11, 87: 10},
        )


if __name__ == "__main__":
    unittest.main()
