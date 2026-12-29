import unittest
import tempfile
from pathlib import Path

from chinese_chess.core.position import START_FEN
from chinese_chess.match.engine_client import EngineClient
from chinese_chess.nnue import NNUEModel, save_model


class EngineClientTests(unittest.TestCase):
    def _poll_until_bestmove(self, engine):
        events = []
        for _ in range(500):
            events.extend(engine.poll_events())
            if any(event.kind == "bestmove" for event in events):
                return events
            self.assertFalse(engine.process.poll() is not None)
            import time

            time.sleep(0.01)
        self.fail("engine did not return a bestmove")

    def test_search_returns_info_and_bestmove(self):
        engine = EngineClient()
        try:
            search_id = engine.start_search((), depth=1)
            events = self._poll_until_bestmove(engine)
            self.assertTrue(any(event.kind == "info" for event in events))
            bestmove = [event for event in events if event.kind == "bestmove"]
            self.assertEqual(len(bestmove), 1)
            self.assertTrue(
                all(event.search_id == search_id for event in events)
            )
            self.assertRegex(bestmove[0].line, r"^bestmove [a-i][0-9][a-i][0-9]$")
        finally:
            engine.close()

    def test_search_process_accepts_explicit_table_sizes(self):
        engine = EngineClient(
            transposition_size_log=19,
            active_transposition_size_log=18,
        )
        try:
            arguments = engine.process.args
            self.assertIn("--table-capacity-log", arguments)
            self.assertEqual(
                arguments[arguments.index("--table-capacity-log") + 1],
                "19",
            )
            self.assertIn("--table-size-log", arguments)
            self.assertEqual(
                arguments[arguments.index("--table-size-log") + 1],
                "18",
            )
            engine.start_search((), depth=1)
            self._poll_until_bestmove(engine)
        finally:
            engine.close()

    def test_search_accepts_an_arbitrary_position_fen(self):
        engine = EngineClient()
        try:
            fen = (
                "4rk3/3P5/4bP3/9/9/8P/9/1p2p2C1/3p1p3/"
                "4K1RR1 w - - 0 1"
            )
            search_id = engine.start_search((), depth=1, fen=fen)
            events = self._poll_until_bestmove(engine)
            bestmove = [
                event for event in events if event.kind == "bestmove"
            ]
            self.assertEqual(len(bestmove), 1)
            self.assertEqual(bestmove[0].search_id, search_id)
            self.assertRegex(
                bestmove[0].line,
                r"^bestmove [a-i][0-9][a-i][0-9]$",
            )
        finally:
            engine.close()

    def test_search_adds_move_history_to_an_arbitrary_position_fen(self):
        engine = EngineClient()
        try:
            search_id = engine.start_search(
                ("h0g2", "h9g7"),
                depth=1,
                fen=START_FEN,
            )
            events = self._poll_until_bestmove(engine)
            bestmove = [
                event for event in events if event.kind == "bestmove"
            ]
            self.assertEqual(len(bestmove), 1)
            self.assertEqual(bestmove[0].search_id, search_id)
            self.assertRegex(
                bestmove[0].line,
                r"^bestmove [a-i][0-9][a-i][0-9]$",
            )
        finally:
            engine.close()

    def test_stop_search_still_returns_bestmove_to_caller(self):
        engine = EngineClient()
        try:
            engine.start_search((), depth=64)
            engine.stop_search()
            events = self._poll_until_bestmove(engine)
            self.assertEqual(
                len([event for event in events if event.kind == "bestmove"]),
                1,
            )
        finally:
            engine.close()

    def test_cancel_search_discards_result_and_keeps_client_usable(self):
        engine = EngineClient()
        try:
            engine.start_search((), depth=64)
            engine.cancel_search()
            events = []
            for _ in range(500):
                events.extend(engine.poll_events())
                if not engine.searching:
                    break
                import time

                time.sleep(0.01)
            self.assertFalse(engine.searching)
            self.assertEqual(
                [event for event in events if event.kind == "bestmove"],
                [],
            )

            search_id = engine.start_search((), depth=1)
            events = self._poll_until_bestmove(engine)
            bestmove = [
                event for event in events if event.kind == "bestmove"
            ]
            self.assertEqual(len(bestmove), 1)
            self.assertEqual(bestmove[0].search_id, search_id)
            self.assertRegex(
                bestmove[0].line,
                r"^bestmove [a-i][0-9][a-i][0-9]$",
            )
        finally:
            engine.close()

    def test_replacement_search_does_not_receive_cancelled_result(self):
        engine = EngineClient()
        try:
            engine.start_search((), depth=1)
            import time

            time.sleep(0.2)
            engine.cancel_search()
            replacement_id = engine.start_search((), depth=1)

            events = self._poll_until_bestmove(engine)
            bestmove = [
                event for event in events if event.kind == "bestmove"
            ]
            self.assertEqual(len(bestmove), 1)
            self.assertEqual(bestmove[0].search_id, replacement_id)
            self.assertRegex(
                bestmove[0].line,
                r"^bestmove [a-i][0-9][a-i][0-9]$",
            )
        finally:
            engine.close()

    def test_evaluator_can_be_switched_without_resetting_engine_client(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.npz"
            save_model(model_path, NNUEModel.random(3))
            engine = EngineClient()
            try:
                old_process = engine.process
                engine.set_evaluator(model_path)
                self.assertIsNot(engine.process, old_process)
                self.assertEqual(engine.nnue_model, model_path)
                engine.start_search((), depth=1)
                events = self._poll_until_bestmove(engine)
                self.assertTrue(
                    any(event.kind == "bestmove" for event in events)
                )

                nnue_process = engine.process
                engine.set_evaluator(None)
                self.assertIsNot(engine.process, nnue_process)
                self.assertIsNone(engine.nnue_model)
                engine.start_search((), depth=1)
                events = self._poll_until_bestmove(engine)
                self.assertTrue(
                    any(event.kind == "bestmove" for event in events)
                )
            finally:
                engine.close()

    def test_invalid_evaluator_keeps_the_existing_engine_alive(self):
        with tempfile.TemporaryDirectory() as directory:
            corrupt = Path(directory) / "broken.npz"
            corrupt.write_bytes(b"not a model")
            engine = EngineClient()
            try:
                process = engine.process
                with self.assertRaises(ValueError):
                    engine.set_evaluator(corrupt)

                self.assertIs(engine.process, process)
                self.assertIsNone(engine.process.poll())
                engine.start_search((), depth=1)
                events = self._poll_until_bestmove(engine)
                self.assertTrue(
                    any(event.kind == "bestmove" for event in events)
                )
            finally:
                engine.close()

    def test_natural_limit_option_keeps_the_engine_searchable(self):
        engine = EngineClient()
        try:
            engine.set_natural_limit(False)
            engine.start_search((), depth=1)
            events = self._poll_until_bestmove(engine)
            self.assertTrue(
                any(event.kind == "bestmove" for event in events)
            )
            engine.set_natural_limit(True)
            engine.start_search((), depth=1)
            events = self._poll_until_bestmove(engine)
            self.assertTrue(
                any(event.kind == "bestmove" for event in events)
            )
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()
