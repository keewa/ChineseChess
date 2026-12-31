import json
import tempfile
import unittest
from pathlib import Path

from chinese_chess.openings.game_file import Opening, opening_position
from chinese_chess.training.synthetic_openings import (
    PoolSpec,
    collect_known_positions,
    generate_fresh_pools,
)


def position_key(opening):
    position = opening_position(opening)
    return tuple(position.pieces), position.side


class SyntheticOpeningPoolTests(unittest.TestCase):
    def test_pools_are_reproducible_disjoint_and_record_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            openings_dir = root / "openings"
            output_dir = root / "generated"
            openings_dir.mkdir()
            output_dir.mkdir()
            existing = Opening("existing", ("h2e2",))
            (openings_dir / "known.json").write_text(
                json.dumps(
                    {
                        "openings": [
                            {
                                "name": existing.name,
                                "moves": list(existing.moves),
                                "fen": existing.fen,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (openings_dir / "metadata.json").write_text(
                json.dumps({"note": "not an opening file"}),
                encoding="utf-8",
            )
            generated = [
                existing,
                Opening("second", ("b2e2",)),
                Opening("third", ("h0g2",)),
            ]
            known, sources = collect_known_positions([openings_dir])

            records = generate_fresh_pools(
                [
                    PoolSpec("v1", 1, 41, "first"),
                    PoolSpec("v2", 1, 42, "second"),
                ],
                output_dir,
                known,
                sources,
                generated_pool=len(generated),
                generator=lambda count, seed: generated,
            )

            first = json.loads(Path(records[0]["path"]).read_text(encoding="utf-8"))
            second = json.loads(Path(records[1]["path"]).read_text(encoding="utf-8"))
            first_key = position_key(
                Opening(
                    first["openings"][0]["name"],
                    tuple(first["openings"][0]["moves"]),
                    first["openings"][0]["fen"],
                )
            )
            second_key = position_key(
                Opening(
                    second["openings"][0]["name"],
                    tuple(second["openings"][0]["moves"]),
                    second["openings"][0]["fen"],
                )
            )
            calls = 0

            def fail_if_called(count, seed):
                nonlocal calls
                calls += 1
                raise AssertionError("existing pool must not be regenerated")

            existing_record = generate_fresh_pools(
                [PoolSpec("v1", 1, 41, "first")],
                output_dir,
                known,
                sources,
                generated_pool=len(generated),
                generator=fail_if_called,
            )

        self.assertEqual(first_key, position_key(Opening("x", ("b2e2",))))
        self.assertEqual(second_key, position_key(Opening("x", ("h0g2",))))
        self.assertNotEqual(first_key, second_key)
        self.assertEqual(sources["opening_files"], 1)
        self.assertEqual(first["provenance"]["excluded_known_positions"], 1)
        self.assertEqual(first["provenance"]["purpose"], "first")
        self.assertEqual(second["provenance"]["purpose"], "second")
        self.assertTrue(existing_record[0]["exists"])
        self.assertEqual(calls, 0)


if __name__ == "__main__":
    unittest.main()
