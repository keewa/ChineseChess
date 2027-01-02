import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from chinese_chess.endgame.corpus import (
    build_corpus,
    compare_sources,
    load_all_corpora,
    load_corpus,
    validate_corpus,
    write_corpus,
)
from chinese_chess.paths import ENDGAME_CORPUS_DIR


def _minimal_xqf(
    title: str = "第1局 测试",
    result: int = 1,
    side: int = 0,
) -> bytes:
    raw = bytearray(0x408)
    raw[0:2] = b"XQ"
    raw[2] = 0x10
    raw[0x33] = result
    raw[0x32] = side
    encoded_title = title.encode("gb18030")
    raw[0x50] = len(encoded_title)
    raw[0x51 : 0x51 + len(encoded_title)] = encoded_title
    positions = [0xFF] * 32
    positions[4] = 40
    positions[11] = 46
    positions[20] = 49
    raw[0x10:0x30] = (
        bytes(positions[index] for index in range(1, 32))
        + bytes([positions[0]])
    )
    from_position, to_position = (46, 47) if side == 0 else (49, 39)
    raw[0x400:0x404] = b"\0\0\0\0"
    raw[0x404:0x408] = bytes(
        (from_position + 0x18, to_position + 0x20, 0, 0)
    )
    return bytes(raw)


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
        self.assertTrue(corpora)
        identifiers = [corpus.identifier for corpus in corpora]
        self.assertEqual(len(identifiers), len(set(identifiers)))
        self.assertEqual(
            len(corpora),
            len(tuple(ENDGAME_CORPUS_DIR.glob("*.json"))),
        )
        for corpus in corpora:
            with self.subTest(corpus=corpus.identifier):
                self.assertEqual(validate_corpus(corpus), ())

    def test_missing_result_byte_uses_positive_title_as_red_win(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)
            (source / "第1局 测试胜.XQF").write_bytes(
                _minimal_xqf(title="第1局 测试胜", result=0)
            )
            corpus = build_corpus(
                source,
                identifier="title-result",
                work="测试书",
                edition="第二集",
                chapter="测试类",
                repository="https://example.invalid/corpus",
                commit="abc123",
            )
            self.assertEqual(corpus.cases[0].book_result, "red")
            self.assertEqual(compare_sources(corpus, source), ())

    def test_missing_result_byte_rejects_ambiguous_title(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)
            (source / "第1局 测试难胜.XQF").write_bytes(
                _minimal_xqf(title="第1局 测试难胜", result=0)
            )
            with self.assertRaisesRegex(ValueError, "缺少有效谱载结果"):
                build_corpus(
                    source,
                    identifier="ambiguous-result",
                    work="测试书",
                    edition="第二集",
                    chapter="测试类",
                    repository="https://example.invalid/corpus",
                    commit="abc123",
                )

    def test_black_to_move_uses_black_result_from_positive_title(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)
            (source / "甲.XQF").write_bytes(
                _minimal_xqf(title="炮卒巧胜", result=0, side=1)
            )
            corpus = build_corpus(
                source,
                identifier="black-side",
                work="测试书",
                edition="第一集",
                chapter="炮卒",
                repository="https://example.invalid/corpus",
                commit="abc123",
                numbering="order",
            )
            self.assertEqual(corpus.cases[0].book_result, "black")
            self.assertTrue(corpus.cases[0].initial_fen.endswith(" b - - 0 1"))
            self.assertEqual(validate_corpus(corpus), ())
            self.assertEqual(compare_sources(corpus, source), ())

    def test_ordered_numbering_can_limit_practical_section(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)
            (source / "乙.XQF").write_bytes(
                _minimal_xqf(title="第二局 乙", result=2, side=1)
            )
            (source / "甲.XQF").write_bytes(
                _minimal_xqf(title="第一局 甲", result=1, side=0)
            )
            corpus = build_corpus(
                source,
                identifier="ordered-limit",
                work="测试书",
                edition="第一集",
                chapter="实战部分",
                repository="https://example.invalid/corpus",
                commit="abc123",
                numbering="order",
                limit=1,
            )
            selected = [case.file for case in corpus.cases]
            self.assertEqual(selected, ["乙.XQF"])
            self.assertEqual(corpus.cases[0].number, 1)
            self.assertTrue(corpus.partial_source)

    def test_excluded_source_files_do_not_fail_source_comparison(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)
            (source / "乙.XQF").write_bytes(
                _minimal_xqf(title="第二局 乙", result=2, side=1)
            )
            (source / "甲.XQF").write_bytes(
                _minimal_xqf(title="第一局 甲", result=1, side=0)
            )
            corpus = build_corpus(
                source,
                identifier="excluded-source",
                work="测试书",
                edition="第一集",
                chapter="实战部分",
                repository="https://example.invalid/corpus",
                commit="abc123",
                numbering="order",
                exclude=["甲.XQF"],
            )
            self.assertEqual([case.file for case in corpus.cases], ["乙.XQF"])
            self.assertTrue(corpus.partial_source)
            self.assertEqual(compare_sources(corpus, source), ())


if __name__ == "__main__":
    unittest.main()
