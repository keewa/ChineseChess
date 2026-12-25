import io
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from chinese_chess.core.position import Position, START_FEN
from chinese_chess.nnue import FEATURE_VERSION
from chinese_chess.core.rules import (
    NO_LEGAL_MOVES,
    RULESET_SIMPLIFIED,
)
from chinese_chess.training.selfplay import (
    GameRecord,
    MoveRecord,
    _build_parser,
    main,
    training_sample_count,
    training_samples,
)
from chinese_chess.training.training_data import (
    FORMAT_VERSION,
    HEADER,
    MAGIC,
    TrainingDataError,
    TrainingDataReader,
    TrainingSample,
    deduplicate_samples,
    read_training_data,
    sha256_file,
    write_training_data,
)


def checked_mate_record():
    return GameRecord(
        ("a1a2",),
        0,
        NO_LEGAL_MOVES,
        RULESET_SIMPLIFIED,
        True,
        game_id="game-一",
        opening="opening-一",
        start_fen="9/9/9/9/9/9/9/9/R8/K2k5 w - - 0 1",
        move_records=(
            MoveRecord(0, "a1a2", 5, 500_000, 1234, 10, "builtin-red"),
        ),
    )


class TrainingDataTests(unittest.TestCase):
    def test_binary_round_trip_preserves_positions_and_labels(self):
        position = Position.from_fen(
            "CRH1k1e2/3ca4/4ea3/9/2hr5/9/9/4E4/4A4/4KA3 w - - 17 42"
        )
        sample = TrainingSample(
            position,
            -1,
            -1_000_000,
            7,
            98_765,
            12,
            44,
            45,
            "开局-一",
            "对局-一",
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.bin"
            count = write_training_data(
                path,
                [sample],
                {"搜索档": "基线", "version": FORMAT_VERSION},
            )
            dataset = read_training_data(path)

            raw = path.read_bytes()
            self.assertEqual(count, 1)
            self.assertEqual(raw[:8], MAGIC)
            self.assertEqual(struct.unpack_from("<I", raw, 8)[0], 1)
            self.assertEqual(dataset.metadata["搜索档"], "基线")
            self.assertEqual(len(dataset.samples), 1)
            restored = dataset.samples[0]
            self.assertEqual(restored.position.fen(), position.fen())
            self.assertEqual(restored.outcome, -1)
            self.assertEqual(restored.search_score, -1_000_000)
            self.assertEqual(restored.depth, 7)
            self.assertEqual(restored.nodes, 98_765)
            self.assertEqual(restored.sequence_index, 12)
            self.assertEqual(restored.move_from, 44)
            self.assertEqual(restored.move_to, 45)
            self.assertEqual(restored.opening_id, "开局-一")
            self.assertEqual(restored.game_id, "对局-一")

    def test_checksum_detects_record_corruption(self):
        sample = TrainingSample(
            Position.from_fen(START_FEN),
            1,
            12,
            3,
            100,
            0,
            1,
            2,
            "opening",
            "game",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.bin"
            write_training_data(path, [sample], {})
            raw = bytearray(path.read_bytes())
            raw[HEADER.size] ^= 1
            path.write_bytes(raw)

            reader = TrainingDataReader(path)
            with self.assertRaisesRegex(
                TrainingDataError,
                "checksum",
            ):
                reader.verify_integrity()

    def test_atomic_write_leaves_the_previous_file_on_failure(self):
        sample = TrainingSample(
            Position.from_fen(START_FEN),
            1,
            12,
            3,
            100,
            0,
            1,
            2,
            "opening",
            "game",
        )

        def failing_samples():
            yield sample
            raise RuntimeError("generation interrupted")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.bin"
            path.write_bytes(b"previous")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                write_training_data(path, failing_samples(), {})

            self.assertEqual(path.read_bytes(), b"previous")
            self.assertEqual(
                list(Path(directory).glob(".training.bin.*.tmp")),
                [],
            )

    def test_only_formal_games_are_exported(self):
        record = checked_mate_record()
        simplified = GameRecord(
            record.moves,
            None,
            "repetition_draw",
            RULESET_SIMPLIFIED,
            False,
            touched_simplified_rule=True,
            game_id="excluded",
            opening="opening-一",
            start_fen=record.start_fen,
            move_records=record.move_records,
        )

        self.assertEqual(training_sample_count([record, simplified]), 1)
        samples = list(training_samples([record, simplified]))
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].outcome, 1)
        self.assertEqual(samples[0].search_score, 500_000)
        self.assertEqual(samples[0].opening_id, "opening-一")
        self.assertEqual(samples[0].game_id, "game-一")

    def test_duplicate_positions_are_removed_by_board_and_side(self):
        position = Position.from_fen(START_FEN)
        first = TrainingSample(
            position,
            1,
            12,
            3,
            100,
            0,
            1,
            2,
            "opening",
            "game-a",
        )
        duplicate = first._replace(
            sequence_index=7,
            game_id="game-b",
        )
        changed_clock = first._replace(
            position=Position(
                list(position.pieces),
                position.side,
                halfmove_clock=9,
            ),
        )

        unique = list(
            deduplicate_samples([first, duplicate, changed_clock])
        )

        self.assertEqual(len(unique), 1)
        self.assertEqual(unique[0].game_id, "game-a")

    def test_selfplay_cli_writes_an_opt_in_training_file(self):
        record = checked_mate_record()
        self.assertIsNone(_build_parser().parse_args([]).dump_training_data)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.bin"
            output = io.StringIO()
            with (
                patch(
                    "chinese_chess.training.selfplay.play_games",
                    return_value=(record,),
                ),
                redirect_stdout(output),
            ):
                exit_code = main(
                    [
                        "--games",
                        "1",
                        "--depth",
                        "5",
                        "--mode",
                        "training",
                        "--dataset-role",
                        "train",
                        "--dump-training-data",
                        str(path),
                    ]
                )

            dataset = read_training_data(path)
            manifest_path = Path(str(path) + ".manifest.json")
            manifest = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
            self.assertEqual(exit_code, 0)
            self.assertEqual(len(dataset.samples), 1)
            self.assertEqual(dataset.metadata["samples"], 1)
            self.assertEqual(
                dataset.metadata["search_profile"],
                "baseline_search_v1",
            )
            self.assertEqual(
                dataset.metadata["evaluator"],
                "material_position_v1",
            )
            self.assertEqual(dataset.metadata["dataset_role"], "train")
            self.assertEqual(manifest["data_file"], path.name)
            self.assertEqual(manifest["records"], 1)
            self.assertEqual(
                manifest["raw_records_before_dedup"],
                1,
            )
            self.assertEqual(manifest["file_bytes"], path.stat().st_size)
            self.assertEqual(
                manifest["sha256"],
                sha256_file(path),
            )
            self.assertEqual(
                manifest["generation"]["feature_version"],
                FEATURE_VERSION,
            )
            self.assertEqual(
                manifest["label_audit"]["occurrences"],
                1,
            )
            self.assertEqual(
                manifest["label_audit"]["conflicting_positions"],
                0,
            )
            self.assertIn('"training_samples": 1', output.getvalue())


if __name__ == "__main__":
    unittest.main()
