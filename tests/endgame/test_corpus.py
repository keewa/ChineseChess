import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from chinese_chess.endgame.corpus import (
    build_corpus,
    load_corpus,
    load_all_corpora,
    validate_corpus,
    write_corpus,
)
from chinese_chess.paths import ENDGAME_CORPUS_DIR


def _minimal_xqf() -> bytes:
    raw = bytearray(0x408)
    raw[0:2] = b"XQ"
    raw[2] = 0x10
    raw[0x33] = 1
    title = "第1局 测试".encode("gb18030")
    raw[0x50] = len(title)
    raw[0x51 : 0x51 + len(title)] = title
    positions = [0xFF] * 32
    positions[4] = 40
    positions[11] = 46
    positions[20] = 49
    raw[0x10:0x30] = (
        bytes(positions[index] for index in range(1, 32))
        + bytes([positions[0]])
    )
    raw[0x400:0x404] = b"\0\0\0\0"
    raw[0x404:0x408] = bytes((46 + 0x18, 47 + 0x20, 0, 0))
    return bytes(raw)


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


class KnightPawnCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus(
            ENDGAME_CORPUS_DIR / "book1-knight-pawn.json"
        )

    def test_chapter_is_complete_and_numbered(self):
        self.assertEqual(self.corpus.chapter, "马兵类（共31局）")
        self.assertEqual(
            [case.number for case in self.corpus.cases],
            list(range(38, 69)),
        )
        self.assertEqual(len(self.corpus.cases), 31)

    def test_manifest_positions_and_mainlines_are_legal(self):
        self.assertEqual(validate_corpus(self.corpus), ())

    def test_source_results_are_recorded_without_changing_them(self):
        results = [case.book_result for case in self.corpus.cases]
        self.assertEqual(results.count("red"), 21)
        self.assertEqual(results.count("draw"), 10)


class DoubleKnightCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus(
            ENDGAME_CORPUS_DIR / "book1-double-knight.json"
        )

    def test_chapter_is_complete_and_numbered(self):
        self.assertEqual(self.corpus.chapter, "双马类（共11局）")
        self.assertEqual(
            [case.number for case in self.corpus.cases],
            list(range(69, 80)),
        )
        self.assertEqual(len(self.corpus.cases), 11)

    def test_manifest_positions_and_mainlines_are_legal(self):
        self.assertEqual(validate_corpus(self.corpus), ())

    def test_source_results_are_recorded_without_changing_them(self):
        results = [case.book_result for case in self.corpus.cases]
        self.assertEqual(results.count("red"), 11)


class KnightCannonCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus(
            ENDGAME_CORPUS_DIR / "book1-knight-cannon.json"
        )

    def test_chapter_is_complete_and_numbered(self):
        self.assertEqual(self.corpus.chapter, "马炮类（共14局）")
        self.assertEqual(
            [case.number for case in self.corpus.cases],
            list(range(130, 144)),
        )
        self.assertEqual(len(self.corpus.cases), 14)

    def test_manifest_positions_and_mainlines_are_legal(self):
        self.assertEqual(validate_corpus(self.corpus), ())

    def test_source_results_are_recorded_without_changing_them(self):
        results = [case.book_result for case in self.corpus.cases]
        self.assertEqual(results.count("red"), 13)
        self.assertEqual(results.count("draw"), 1)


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


class AllCorpusTests(unittest.TestCase):
    def test_builds_and_writes_manifest_from_fixed_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "来源"
            source.mkdir()
            (source / "第1局 测试.XQF").write_bytes(_minimal_xqf())
            corpus = build_corpus(
                source,
                identifier="test-corpus",
                work="测试书",
                edition="第一集",
                chapter="测试类（共1局）",
                repository="https://example.invalid/corpus",
                commit="abc123",
                source_path="书/残局/测试类",
            )
            output = root / "book.json"
            corpus = replace(
                corpus,
                cases=(replace(corpus.cases[0], guide_mainline=True),),
            )
            write_corpus(corpus, output)
            self.assertEqual(load_corpus(output), corpus)
            self.assertTrue(load_corpus(output).cases[0].guide_mainline)
            self.assertEqual(corpus.cases[0].mainline, ("e6e7",))
            self.assertEqual(len(corpus.cases[0].sha256), 64)
            self.assertEqual(validate_corpus(corpus), ())

    def test_all_corpus_manifests_are_valid(self):
        corpora = load_all_corpora()
        self.assertEqual(
            {corpus.identifier for corpus in corpora},
            {
                "shiyong-canjv-1-pawn",
                "shiyong-canjv-1-knight",
                "shiyong-canjv-1-knight-pawn",
                "shiyong-canjv-1-double-knight",
                "shiyong-canjv-1-knight-cannon",
                "shiyong-canjv-1-cannon",
                "shiyong-canjv-1-cannon-pawn",
                "shiyong-canjv-1-double-cannon",
            },
        )
        for corpus in corpora:
            with self.subTest(corpus=corpus.identifier):
                self.assertEqual(validate_corpus(corpus), ())


if __name__ == "__main__":
    unittest.main()
