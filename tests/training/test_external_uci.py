import tempfile
import unittest
from pathlib import Path

from chinese_chess.core.position import START_FEN
from chinese_chess.search.results import MATE_SCORE
from chinese_chess.training.external_uci import (
    ExternalEngineConfig,
    ExternalUciPlayer,
)
from chinese_chess.training.resumable_selfplay import initialize_job
from chinese_chess.training.selfplay import EngineConfig
from chinese_chess.training.shard_data import sha256_file, write_json_atomic


class ExternalUciTests(unittest.TestCase):
    def test_parse_info_extracts_centipawn_and_mate_scores(self):
        info = ExternalUciPlayer._parse_info(
            "info depth 9 seldepth 12 multipv 1 score cp -45 nodes 1234 "
            "nps 53000 hashfull 0 tbhits 0 time 23 pv h2e2 b9c7"
        )
        self.assertEqual(info["depth"], 9)
        self.assertEqual(info["score"], -45)
        self.assertEqual(info["nodes"], 1234)
        self.assertEqual(info["time"], 23)

        positive = ExternalUciPlayer._parse_info(
            "info depth 7 score mate 3 nodes 50 time 2 pv h2e2"
        )
        negative = ExternalUciPlayer._parse_info(
            "info depth 7 score mate -4 nodes 50 time 2 pv h2e2"
        )
        self.assertEqual(positive["score"], MATE_SCORE - 6)
        self.assertEqual(negative["score"], -(MATE_SCORE - 8))

    def test_external_player_requires_engine_command(self):
        with self.assertRaises(ValueError):
            ExternalUciPlayer(EngineConfig("missing"), Path("."))

    def test_external_engine_job_pins_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            engines = root / "engines"
            engines.mkdir()
            engine = engines / "engine.exe"
            engine.write_bytes(b"external-engine-placeholder")
            other = engines / "other.exe"
            other.write_bytes(b"other-engine")
            openings = root / "openings.json"
            write_json_atomic(
                openings,
                {
                    "openings": [
                        {
                            "name": "start",
                            "moves": [],
                            "fen": START_FEN,
                        }
                    ]
                },
            )
            job_dir = root / "job"
            config = ExternalEngineConfig(
                engine,
                name="external-test",
                hash_mb=32,
            )
            job = initialize_job(
                job_dir,
                openings,
                "train",
                7,
                200,
                None,
                1,
                external_engine=config,
            )
            self.assertEqual(job["search_profile"], "external_uci_v1")
            self.assertEqual(
                job["engines"],
                {"red": "external-test", "black": "external-test"},
            )
            self.assertEqual(
                job["external_engine"]["path"], str(engine.resolve())
            )
            self.assertEqual(
                job["external_engine"]["sha256"], sha256_file(engine)
            )
            self.assertEqual(job["external_engine"]["hash_mb"], 32)
            self.assertNotIn("nnue_model", job)

            reopened = initialize_job(
                job_dir,
                openings,
                "train",
                7,
                200,
                None,
                2,
                external_engine=config,
            )
            self.assertEqual(reopened["fingerprint"], job["fingerprint"])
            with self.assertRaises(ValueError):
                initialize_job(
                    job_dir,
                    openings,
                    "train",
                    7,
                    200,
                    None,
                    1,
                    external_engine=ExternalEngineConfig(
                        other,
                        name="external-test",
                    ),
                )
            with self.assertRaises(ValueError):
                initialize_job(
                    root / "bad-job",
                    openings,
                    "train",
                    7,
                    200,
                    None,
                    1,
                    nnue_model=engine,
                    external_engine=config,
                )


if __name__ == "__main__":
    unittest.main()
