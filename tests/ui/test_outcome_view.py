import json
import tempfile
import unittest
from pathlib import Path

from chinese_chess.core.position import Position, START_FEN
from chinese_chess.training.outcome_view import build_outcome_view
from chinese_chess.training.shard_data import (
    append_packet,
    create_shard,
    sample_to_dict,
)
from chinese_chess.training.training_data import (
    TrainingDataReader,
    TrainingSample,
    write_training_data,
)


def sample(outcome, labeled=True, score=100):
    return TrainingSample(
        Position.from_fen(START_FEN),
        outcome,
        score,
        4,
        100,
        0,
        1,
        2,
        "opening",
        "game",
        labeled,
    )


def packet(task_id, value, labeled=True):
    return {
        "task_id": task_id,
        "outcome_labeled": labeled,
        "samples": [sample_to_dict(value)],
    }


class OutcomeViewTests(unittest.TestCase):
    def test_view_keeps_only_labeled_outcomes_and_ignores_retry_packet(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job_dir = root / "job"
            shard = job_dir / "shards" / "worker.shard"
            create_shard(shard)
            packets = (
                packet(0, sample(1)),
                packet(0, sample(-1, score=-100)),
                packet(1, sample(0, labeled=False)),
                packet(2, sample(0)),
                packet(3, sample(-1, score=-200)),
            )
            with shard.open("ab", buffering=0) as stream:
                for value in packets:
                    append_packet(stream, value)
            (job_dir / "job.json").write_text(
                json.dumps(
                    {
                        "fingerprint": "test-job",
                        "depth": 4,
                        "max_plies": 300,
                        "nodes_per_move": None,
                        "dataset_role": "train",
                    }
                ),
                encoding="utf-8",
            )
            reference = root / "reference.bin"
            write_training_data(
                reference,
                [sample(1)],
                {"dataset_role": "train"},
            )
            output = root / "view.bin"

            summary = build_outcome_view(
                job_dir,
                output,
                compare_bin=reference,
            )

            reader = TrainingDataReader(output)
            reader.verify_integrity()
            records = list(reader)
            manifest = json.loads(
                Path(str(output) + ".manifest.json").read_text(
                    encoding="utf-8"
                )
            )

        self.assertEqual(summary["samples"], 2)
        self.assertEqual(summary["raw_outcome_counts"], {"-1": 1, "0": 2, "1": 1})
        self.assertEqual(
            [value.outcome for value in records],
            [1, -1],
        )
        self.assertEqual(reader.metadata["view"], "outcome_plus_minus_one_only")
        self.assertEqual(
            summary["position_comparison"]["new_positions_not_in_reference"],
            0,
        )
        self.assertEqual(manifest["sha256"], summary["sha256"])


if __name__ == "__main__":
    unittest.main()
