import unittest

from chinese_chess.endgame.corpus import load_corpus, load_all_corpora, validate_corpus
from chinese_chess.paths import ENDGAME_CORPUS_DIR


class EndgameCorpusTests(unittest.TestCase):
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


class KnightCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus(ENDGAME_CORPUS_DIR / "book1-knight.json")

    def test_chapter_is_complete_and_numbered(self):
        self.assertEqual(self.corpus.chapter, "马类（共9局）")
        self.assertEqual(
            [case.number for case in self.corpus.cases],
            list(range(29, 38)),
        )
        self.assertEqual(len(self.corpus.cases), 9)

    def test_manifest_positions_and_mainlines_are_legal(self):
        self.assertEqual(validate_corpus(self.corpus), ())

    def test_source_results_are_recorded_without_changing_them(self):
        results = [case.book_result for case in self.corpus.cases]
        self.assertEqual(results.count("red"), 7)
        self.assertEqual(results.count("draw"), 2)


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


class AllCorpusTests(unittest.TestCase):
    def test_all_corpus_manifests_are_valid(self):
        corpora = load_all_corpora()
        self.assertEqual(
            {corpus.identifier for corpus in corpora},
            {
                "shiyong-canjv-1-pawn",
                "shiyong-canjv-1-knight",
                "shiyong-canjv-1-cannon",
                "shiyong-canjv-1-cannon-pawn",
            },
        )
        for corpus in corpora:
            with self.subTest(corpus=corpus.identifier):
                self.assertEqual(validate_corpus(corpus), ())


if __name__ == "__main__":
    unittest.main()
