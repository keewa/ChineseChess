import unittest

from chinese_chess.engine_client import EngineClient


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
            engine.start_search((), depth=1)
            events = self._poll_until_bestmove(engine)
            self.assertTrue(any(event.kind == "info" for event in events))
            bestmove = [event for event in events if event.kind == "bestmove"]
            self.assertEqual(len(bestmove), 1)
            self.assertRegex(bestmove[0].line, r"^bestmove [a-i][0-9][a-i][0-9]$")
        finally:
            engine.close()

    def test_cancel_search_still_returns_bestmove_to_caller(self):
        engine = EngineClient()
        try:
            engine.start_search((), depth=64)
            engine.cancel_search()
            events = self._poll_until_bestmove(engine)
            self.assertEqual(
                len([event for event in events if event.kind == "bestmove"]),
                1,
            )
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()
