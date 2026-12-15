import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from chinese_chess.heldout_gate import (
    GATE_VERSION,
    HeldoutGateError,
    validate_heldout_approval,
)
from chinese_chess.nnue import NNUEModel, save_model
from chinese_chess.selfplay import main
from chinese_chess.training_data import sha256_file


ROOT = Path(__file__).resolve().parent.parent


class HeldoutGateTests(unittest.TestCase):
    def _fixture(self, root):
        model = root / "candidate.npz"
        save_model(model, NNUEModel.random(3))
        coverage_manifest = root / "train.bin.manifest.json"
        coverage_manifest.write_text(
            json.dumps(
                {
                    "generation": {
                        "coverage": {"total_unique_positions": 100}
                    }
                }
            ),
            encoding="utf-8",
        )
        feature_report = root / "features.json"
        feature_report.write_text(
            json.dumps({"model_evaluated": True}),
            encoding="utf-8",
        )
        development_report = root / "development.json"
        development_report.write_text(
            json.dumps(
                {
                    "settings": {
                        "mode": "comparison",
                        "opening_splits": {
                            "development-opening": "development"
                        },
                    },
                    "games": [
                        {
                            "opening": "development-opening",
                            "engines": {
                                "red": "candidate",
                                "black": "baseline",
                            },
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        approval = root / "approval.json"
        approval.write_text(
            json.dumps(
                {
                    "gate_version": GATE_VERSION,
                    "checks": {
                        "coverage": True,
                        "features": True,
                        "development": True,
                    },
                    "frozen_config": {
                        "depth": 4,
                        "max_plies": 300,
                        "nodes_per_move": None,
                    },
                    "candidate_model": {
                        "path": model.name,
                        "sha256": sha256_file(model),
                        "engine_name": "candidate",
                    },
                    "data_manifests": [
                        {
                            "path": coverage_manifest.name,
                            "sha256": sha256_file(coverage_manifest),
                        }
                    ],
                    "feature_report": {
                        "path": feature_report.name,
                        "sha256": sha256_file(feature_report),
                    },
                    "development_report": {
                        "path": development_report.name,
                        "sha256": sha256_file(development_report),
                    },
                }
            ),
            encoding="utf-8",
        )
        return approval, model, development_report

    def test_complete_frozen_evidence_unlocks_heldout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            approval, model, _ = self._fixture(root)
            result = validate_heldout_approval(
                approval,
                [model, None],
                4,
                300,
                None,
            )

        self.assertEqual(result["candidate_engine_name"], "candidate")
        self.assertEqual(result["data_manifest_count"], 1)

    def test_model_or_development_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            approval, model, development = self._fixture(root)
            save_model(model, NNUEModel.random(9))
            with self.assertRaisesRegex(HeldoutGateError, "hash mismatch"):
                validate_heldout_approval(
                    approval,
                    [model],
                    4,
                    300,
                    None,
                )

            approval, model, development = self._fixture(root)
            data = json.loads(development.read_text(encoding="utf-8"))
            data["settings"]["opening_splits"][
                "development-opening"
            ] = "heldout"
            development.write_text(json.dumps(data), encoding="utf-8")
            manifest = json.loads(approval.read_text(encoding="utf-8"))
            manifest["development_report"]["sha256"] = sha256_file(
                development
            )
            approval.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(
                HeldoutGateError,
                "non-development",
            ):
                validate_heldout_approval(
                    approval,
                    [model],
                    4,
                    300,
                    None,
                )

    def test_cli_refuses_heldout_without_approval(self):
        with redirect_stderr(io.StringIO()):
            exit_code = main(
                [
                    "--openings-file",
                    str(ROOT / "data" / "openings" / "wxf_real"),
                    "--opening-split",
                    "heldout",
                    "--mode",
                    "comparison",
                    "--games",
                    "1",
                ]
            )
        self.assertEqual(exit_code, 2)


if __name__ == "__main__":
    unittest.main()
