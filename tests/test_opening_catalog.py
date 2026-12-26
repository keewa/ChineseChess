import json
import tempfile
import unittest
from pathlib import Path

from chinese_chess.core.position import START_FEN
from chinese_chess.openings.catalog import (
    REQUIRED_PLIES,
    classify_opening,
    iter_iccs_games,
    sample_weighted_catalog,
    select_wxf_catalog,
)
from chinese_chess.openings.game_file import load_openings


ROOT = Path(__file__).resolve().parent.parent


def tracked_opening(name):
    path = ROOT / "data" / "openings" / "wxf_real" / (name + ".json")
    return json.loads(path.read_text(encoding="utf-8"))["openings"][0]


def iccs_game(opening, event="Test Event"):
    moves = " ".join(
        move[:2].upper() + "-" + move[2:].upper()
        for move in opening["moves"][:REQUIRED_PLIES]
    )
    return (
        '[Game "Chinese Chess"]\n'
        '[Event "{}"]\n'
        '[Red "Red Player"]\n'
        '[Black "Black Player"]\n'
        '[Result "1-0"]\n'
        '[FEN "{}"]\n'
        '[Format "ICCS"]\n'
        "1. {}\n"
        "1-0\n\n"
    ).format(event, opening.get("fen", START_FEN), moves)


class OpeningCatalogTests(unittest.TestCase):
    def test_iccs_parser_reads_complete_games_and_ignores_truncated_tail(self):
        opening = tracked_opening("中炮对屏风马_01")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "games.pgns"
            path.write_text(
                iccs_game(opening) + '[Game "Chinese Chess"]\n[FEN "x"]\n',
                encoding="utf-8",
            )
            games = list(iter_iccs_games(path))

        self.assertEqual(len(games), 1)
        self.assertEqual(games[0].index, 1)
        self.assertEqual(games[0].headers["Event"], "Test Event")
        self.assertEqual(
            games[0].moves,
            tuple(opening["moves"][:REQUIRED_PLIES]),
        )

    def test_family_classifier_uses_first_red_move_and_central_setup(self):
        self.assertEqual(
            classify_opening(tracked_opening("中炮对屏风马_01")["moves"]),
            "central_cannon_vs_screen_horse",
        )
        self.assertEqual(
            classify_opening(tracked_opening("仙人指路_01")["moves"]),
            "immortal_guide",
        )
        self.assertEqual(
            classify_opening(tracked_opening("飞相局_01")["moves"]),
            "flying_elephant",
        )
        self.assertEqual(
            classify_opening(tracked_opening("起马局_01")["moves"]),
            "horse_opening",
        )

    def test_selection_writes_traceable_catalog_and_deduplicates_positions(self):
        first = tracked_opening("中炮对屏风马_01")
        second = tracked_opening("中炮对屏风马_25")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "games.pgns"
            source.write_text(
                iccs_game(first) + iccs_game(second) + iccs_game(first),
                encoding="utf-8",
            )
            output = root / "openings.json"
            selection = select_wxf_catalog(
                source,
                output,
                per_family=2,
                max_games=10,
                source_repository="example/repository",
                source_commit="abc123",
            )
            loaded = load_openings(output)
            manifest = json.loads(
                Path(str(output) + ".manifest.json").read_text(
                    encoding="utf-8"
                )
            )

        self.assertEqual(len(selection.openings), 2)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(manifest["scanned_games"], 3)
        self.assertEqual(manifest["scan_report"]["duplicate_position"], 1)
        self.assertEqual(manifest["source_commit"], "abc123")
        self.assertEqual(len(manifest["source_file_sha256"]), 64)

    def test_weighted_selection_follows_popularity_with_small_coverage_floor(self):
        openings = load_openings(ROOT / "data" / "openings" / "wxf_real")
        repeated = next(
            opening
            for opening in openings
            if classify_opening(opening.moves)
            == "central_cannon_vs_screen_horse"
        )
        text = "".join(iccs_game(opening._asdict()) for opening in openings)
        text += "".join(iccs_game(repeated._asdict()) for _ in range(30))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "games.pgns"
            source.write_text(text, encoding="utf-8")
            first = sample_weighted_catalog(
                source,
                root / "first.json",
                total=35,
                coverage_fraction=0.20,
                max_games=500,
                seed=7,
            )
            second = sample_weighted_catalog(
                source,
                root / "second.json",
                total=35,
                coverage_fraction=0.20,
                max_games=500,
                seed=7,
            )

        self.assertEqual(len(first.openings), 35)
        self.assertEqual(
            [opening.name for opening in first.openings],
            [opening.name for opening in second.openings],
        )
        self.assertTrue(
            all(value == 1 for value in first.manifest["coverage_counts"].values())
        )
        natural = first.manifest["natural_counts"]
        self.assertGreater(
            natural["central_cannon_vs_screen_horse"],
            natural["horse_opening"],
        )
        self.assertEqual(
            first.manifest["observed_occurrences"][
                "central_cannon_vs_screen_horse"
            ],
            sum(
                classify_opening(opening.moves)
                == "central_cannon_vs_screen_horse"
                for opening in openings
            )
            + 30,
        )


if __name__ == "__main__":
    unittest.main()
