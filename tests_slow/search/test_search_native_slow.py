import unittest

from chinese_chess.core.position import Position
from chinese_chess.search import native_search_available, search


@unittest.skipUnless(
    native_search_available(),
    "optional native search extension is not built",
)
class NativeSearchDepthTests(unittest.TestCase):
    def assert_same_search(self, position, depth, **options):
        expected = search(position, depth, backend="python", **options)
        actual = search(position, depth, backend="native", **options)
        self.assertEqual(actual, expected)

    def test_depth_six_middlegame_matches_python(self):
        self.assert_same_search(
            Position.from_fen(
                "CRH1k1e2/3ca4/4ea3/9/2hr5/9/9/4E4/4A4/4KA3 w - - 0 1"
            ),
            6,
        )


if __name__ == "__main__":
    unittest.main()
