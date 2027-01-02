import unittest

from chinese_chess.endgame.corpus import load_corpus, validate_corpus
from chinese_chess.paths import ENDGAME_CORPUS_DIR


class PaozuZhuanjiCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus(
            ENDGAME_CORPUS_DIR / "paozu-zhuanji.json"
        )
        cls.cases = {case.number: case for case in cls.corpus.cases}

    def test_chapter_is_complete_and_numbered(self):
        self.assertEqual(self.corpus.chapter, "炮卒专集（实战143局）")
        self.assertEqual(
            [case.number for case in self.corpus.cases],
            list(range(1, 144)),
        )
        self.assertTrue(self.corpus.partial_source)

    def test_manifest_positions_and_mainlines_are_legal(self):
        self.assertEqual(validate_corpus(self.corpus), ())

    def test_source_results_are_recorded_with_black_side_to_move(self):
        results = [case.book_result for case in self.corpus.cases]
        sides = [case.initial_fen.split()[1] for case in self.corpus.cases]
        self.assertEqual(results.count("black"), 131)
        self.assertEqual(results.count("draw"), 12)
        self.assertEqual(results.count("red"), 0)
        self.assertEqual(sides.count("b"), 141)
        self.assertEqual(sides.count("w"), 2)

    def test_known_bad_source_files_are_excluded(self):
        excluded = {
            "炮高卒单缺士必胜士相全[中相局](4).xqf",
            "炮高卒单缺士必胜士相全[中相局](5).xqf",
            "炮双卒单士巧胜车马单缺相.xqf",
            "炮高卒巧胜马三兵单缺象.xqf",
        }
        names = {case.file for case in self.corpus.cases}
        self.assertTrue(excluded.isdisjoint(names))


if __name__ == "__main__":
    unittest.main()
