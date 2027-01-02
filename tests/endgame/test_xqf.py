import unittest

from chinese_chess.endgame.xqf import XqfError, parse_xqf, validate_game


def _minimal_xqf(side: int = 0) -> bytes:
    raw = bytearray(0x408)
    raw[0:2] = b"XQ"
    raw[2] = 0x10
    raw[0x33] = 1
    raw[0x32] = side
    title = "第一局 测试".encode("gb18030")
    raw[0x50] = len(title)
    raw[0x51 : 0x51 + len(title)] = title

    positions = [0xFF] * 32
    positions[4] = 40
    positions[11] = 46
    positions[20] = 49
    raw[0x10:0x30] = bytes(positions[index] for index in range(1, 32)) + bytes([positions[0]])

    from_position, to_position = (46, 47) if side == 0 else (49, 39)
    raw[0x400:0x404] = b"\0\0\0\0"
    raw[0x404:0x408] = bytes(
        (from_position + 0x18, to_position + 0x20, 0, 0)
    )
    return bytes(raw)


def _minimal_old_xqf() -> bytes:
    raw = bytearray(0x410)
    raw[0:2] = b"XQ"
    raw[2] = 0x0A
    raw[0x33] = 3
    title = "旧版棋谱".encode("gb18030")
    raw[0x50] = len(title)
    raw[0x51 : 0x51 + len(title)] = title

    positions = [0xFF] * 32
    positions[4] = 40
    positions[11] = 46
    positions[20] = 49
    raw[0x10:0x30] = bytes(positions)

    raw[0x408:0x410] = bytes((46 + 0x18, 47 + 0x20, 0, 0, 0, 0, 0, 0))
    return bytes(raw)


class XqfTests(unittest.TestCase):
    def test_reads_title_position_result_and_mainline(self):
        game = parse_xqf(_minimal_xqf())
        self.assertEqual(game.title, "第一局 测试")
        self.assertEqual(game.result, "red")
        self.assertEqual(game.initial_fen, "4k4/9/9/4P4/9/9/9/9/9/4K4 w - - 0 1")
        self.assertEqual(game.mainline, ("e6e7",))
        self.assertEqual(game.node_count, 1)
        self.assertEqual(validate_game(game), ())

    def test_rejects_non_xqf_data(self):
        with self.assertRaises(XqfError):
            parse_xqf(b"not an xqf file")

    def test_reads_legacy_encoding(self):
        game = parse_xqf(_minimal_old_xqf())
        self.assertEqual(game.title, "旧版棋谱")
        self.assertEqual(game.result, "draw")
        self.assertEqual(game.mainline, ("e6e7",))
        self.assertEqual(validate_game(game), ())

    def test_reads_black_side_to_move(self):
        game = parse_xqf(_minimal_xqf(side=1))
        self.assertEqual(game.initial_fen, "4k4/9/9/4P4/9/9/9/9/9/4K4 b - - 0 1")
        self.assertEqual(game.mainline, ("e9d9",))
        self.assertEqual(validate_game(game), ())

    def test_rejects_invalid_side_flag(self):
        raw = bytearray(_minimal_xqf())
        raw[0x32] = 2
        with self.assertRaisesRegex(XqfError, "side-to-move"):
            parse_xqf(bytes(raw))


if __name__ == "__main__":
    unittest.main()
