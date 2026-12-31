import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from chinese_chess.nnue.training import load_training_datasets
from chinese_chess.core.position import Position, START_FEN
from chinese_chess.core.layout import RED
from chinese_chess.openings.game_file import Opening
from chinese_chess.training.resumable_selfplay import (
    _claim_next,
    _counts,
    _finish_task,
    _process_exists,
    _release_claims,
    _state_directory,
    _packet_for_record,
    initialize_job,
)
from chinese_chess.core.rules import RULESET_SIMPLIFIED
from chinese_chess.training.selfplay import GameRecord, MoveRecord, all_training_samples
from chinese_chess.training.shard_data import (
    FRAME_HEADER,
    append_packet,
    build_catalog_document,
    create_shard,
    diagnose_packets,
    load_shard_catalog,
    read_shard,
    sample_from_dict,
    sample_to_dict,
    write_json_atomic,
)
from chinese_chess.training.training_data import TrainingSample, write_training_data


def sample(opening="opening-a", outcome=1, score=100):
    return TrainingSample(
        Position.from_fen(START_FEN),
        outcome,
        score,
        4,
        100,
        0,
        1,
        2,
        opening,
        opening + "-game",
    )


def packet(task_id, training_sample):
    return {
        "task_id": task_id,
        "opening_id": training_sample.opening_id,
        "opening_family": "test",
        "game_id": training_sample.game_id,
        "reason": "no_legal_moves",
        "winner": 1,
        "result": "red",
        "formal_data_eligible": True,
        "touched_simplified_rule": False,
        "samples": [sample_to_dict(training_sample)],
    }


class ShardDataTests(unittest.TestCase):
    def test_initialize_job_pins_nnue_evaluator_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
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
            model = root / "model.npz"
            model.write_bytes(b"candidate22")
            job = initialize_job(
                root / "job",
                openings,
                "train",
                4,
                300,
                None,
                1,
                nnue_model=model,
            )
            self.assertEqual(job["nnue_model"], str(model.resolve()))
            self.assertEqual(
                job["nnue_model_sha256"],
                __import__(
                    "chinese_chess.training.shard_data",
                    fromlist=["sha256_file"],
                ).sha256_file(model),
            )
            self.assertEqual(job["search_profile"], "nnue_search_v1")

            other = root / "other.npz"
            other.write_bytes(b"other")
            with self.assertRaises(ValueError):
                initialize_job(
                    root / "job",
                    openings,
                    "train",
                    4,
                    300,
                    None,
                    1,
                    nnue_model=other,
                )

    def test_process_exists_distinguishes_live_and_exited_process(self):
        self.assertTrue(_process_exists(os.getpid()))
        process = subprocess.Popen(
            [sys.executable, "-c", "pass"],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        process.wait(timeout=10)
        self.assertFalse(_process_exists(process.pid))

    def test_draw_and_unresolved_games_keep_score_samples_and_only_mask_outcome(self):
        position = Position.from_fen(START_FEN)
        move = position.legal_moves()[0]
        move_record = MoveRecord(RED, move.coordinate(), 4, 12, 100, 1, "builtin")
        opening = Opening("test", (), START_FEN, "test", "", "test")
        draw = GameRecord(
            (move.coordinate(),),
            None,
            "natural_limit_draw",
            RULESET_SIMPLIFIED,
            False,
            False,
            "draw-game",
            "test",
            "test",
            "",
            "test",
            "standard",
            START_FEN,
            (),
            None,
            "builtin",
            "builtin",
            (move_record,),
        )
        unresolved = GameRecord(
            (move.coordinate(),),
            None,
            "unresolved",
            RULESET_SIMPLIFIED,
            False,
            False,
            "unresolved-game",
            "test",
            "test",
            "",
            "test",
            "standard",
            START_FEN,
            (),
            None,
            "builtin",
            "builtin",
            (move_record,),
        )

        draw_samples = list(all_training_samples(draw))
        unresolved_samples = list(all_training_samples(unresolved))
        draw_packet = _packet_for_record(0, opening, draw)
        unresolved_packet = _packet_for_record(1, opening, unresolved)

        self.assertEqual(len(draw_samples), 1)
        self.assertEqual(draw_samples[0].outcome, 0)
        self.assertEqual(len(unresolved_samples), 1)
        self.assertTrue(draw_packet["outcome_labeled"])
        self.assertEqual(draw_packet["search_label_scope"], "rule_sensitive")
        self.assertEqual(len(draw_packet["samples"]), 1)
        self.assertFalse(unresolved_packet["outcome_labeled"])
        self.assertEqual(len(unresolved_packet["samples"]), 1)

    def test_atomic_task_claims_allow_retry_without_duplicate_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("claims", "done", "failed", "attempts"):
                _state_directory(root, name)

            first = _claim_next(root, 1, 2)
            second = _claim_next(root, 2, 2)
            self.assertEqual(first, (0, 1))
            self.assertEqual(second, (1, 1))
            self.assertIsNone(_claim_next(root, 3, 2))

            _finish_task(root, 0)
            self.assertEqual(
                _counts(root, 2),
                {"done": 1, "running": 1, "pending": 0},
            )
            _release_claims(root, 3, slot=2)
            self.assertEqual(_claim_next(root, 3, 2), (1, 2))

            _release_claims(root, 2, slot=3)
            self.assertEqual(
                _counts(root, 2),
                {"done": 1, "running": 0, "pending": 0, "failed": 1},
            )

    def test_sample_roundtrip_uses_fen_and_keeps_labels(self):
        original = sample(outcome=-1, score=-321)
        restored = sample_from_dict(sample_to_dict(original))
        self.assertEqual(restored.position.fen(), original.position.fen())
        self.assertEqual(restored.outcome, -1)
        self.assertEqual(restored.search_score, -321)
        self.assertTrue(restored.outcome_labeled)

        unresolved = original._replace(outcome=0, outcome_labeled=False)
        restored_unresolved = sample_from_dict(sample_to_dict(unresolved))
        self.assertFalse(restored_unresolved.outcome_labeled)

    def test_framed_shard_ignores_only_an_incomplete_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "worker.shard"
            create_shard(path)
            with path.open("ab", buffering=0) as stream:
                append_packet(stream, packet(0, sample()))
            with path.open("ab") as stream:
                stream.write(FRAME_HEADER.pack(999, 0))
                stream.write(b"partial")

            contents = read_shard(path)

        self.assertEqual(len(contents.packets), 1)
        self.assertEqual(len(contents.warnings), 1)
        self.assertIn("incomplete", contents.warnings[0])

    def test_diagnostics_keep_natural_repeats_but_drop_retry_packet_for_training(self):
        first = packet(0, sample(outcome=1, score=100))
        retry = packet(0, sample(outcome=1, score=100))
        second = packet(1, sample("opening-b", outcome=-1, score=80))
        diagnostics = diagnose_packets([first, retry, second])

        self.assertEqual(diagnostics["task_records"], 3)
        self.assertEqual(diagnostics["unique_tasks"], 2)
        self.assertEqual(diagnostics["accidental_duplicate_task_records"], 1)
        self.assertEqual(diagnostics["sample_occurrences"], 2)
        self.assertEqual(diagnostics["unique_positions"], 1)
        self.assertEqual(diagnostics["natural_duplicate_occurrences"], 1)
        self.assertEqual(
            diagnostics["positions_with_conflicting_outcomes"],
            1,
        )
        self.assertEqual(
            diagnostics["positions_with_conflicting_search_scores"],
            1,
        )

    def test_catalog_training_loader_preserves_repeats_and_ignores_task_retry(self):
        first = packet(0, sample("opening-a"))
        retry = packet(0, sample("opening-a"))
        second = packet(1, sample("opening-b"))
        job = {
            "dataset_role": "train",
            "fingerprint": "job",
            "depth": 4,
            "max_plies": 300,
            "nodes_per_move": None,
            "engines": {"red": "builtin", "black": "builtin"},
            "search_profile": "baseline_search_v1",
            "ruleset": "simplified_anti_repetition_v2",
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shard = root / "shards" / "worker.shard"
            create_shard(shard)
            with shard.open("ab", buffering=0) as stream:
                for value in (first, retry, second):
                    append_packet(stream, value)
            catalog = root / "dataset.catalog.json"
            write_json_atomic(
                catalog,
                build_catalog_document(
                    job,
                    [{
                        "path": "shards/worker.shard",
                        "sha256": __import__(
                            "chinese_chess.training.shard_data",
                            fromlist=["sha256_file"],
                        ).sha256_file(shard),
                    }],
                    diagnose_packets([first, retry, second]),
                ),
            )
            metadata, samples = load_shard_catalog(catalog)
            validation_path = root / "validation.bin"
            write_training_data(
                validation_path,
                [sample("validation-opening")],
                {"dataset_role": "validation"},
            )
            datasets = load_training_datasets(
                [catalog],
                [validation_path],
            )

        self.assertTrue(metadata["shard_catalog"])
        self.assertEqual(metadata["dataset_role"], "train")
        self.assertEqual(len(samples), 2)
        self.assertEqual(len(datasets.train), 2)
        self.assertEqual(
            [value.opening_id for value in datasets.train],
            ["opening-a", "opening-b"],
        )


if __name__ == "__main__":
    unittest.main()
