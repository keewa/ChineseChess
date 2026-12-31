import random
import time
import unittest

from chinese_chess.core.position import Position, START_FEN
from chinese_chess.search import search


def state_snapshot(position):
    return (
        position.fen(),
        position.side,
        position.halfmove_clock,
        position.fullmove_number,
        tuple(position.pieces),
        tuple(position.color_masks),
        position.all_occupied,
        position.zobrist_hash,
        tuple(position._piece_by_square),
    )


class StateConsistencyTests(unittest.TestCase):
    def test_random_play_matches_rebuilt_state_and_unwinds_exactly(self):
        randomizer = random.Random(20261215)
        position = Position.from_fen(START_FEN)
        states = [state_snapshot(position)]
        undos = []
        capture_count = 0

        for step in range(60):
            if step % 9 == 4:
                undos.append(("null", position.push_null()))
            else:
                moves = position.legal_moves()
                if not moves:
                    break
                captures = [
                    move
                    for move in moves
                    if position.piece_at(move.to_square) is not None
                ]
                if captures and randomizer.randrange(4):
                    move = randomizer.choice(captures)
                    capture_count += 1
                else:
                    move = randomizer.choice(moves)
                undos.append(("move", position.push(move)))

            rebuilt = Position.from_fen(position.fen())
            self.assertEqual(state_snapshot(position), state_snapshot(rebuilt))
            self.assertEqual(
                [move.coordinate() for move in position.legal_moves()],
                [move.coordinate() for move in rebuilt.legal_moves()],
            )
            states.append(state_snapshot(position))

        self.assertGreater(len(undos), 30)
        self.assertGreater(capture_count, 0)
        while undos:
            kind, undo = undos.pop()
            if kind == "null":
                position.pop_null(undo)
            else:
                position.pop(undo)
            states.pop()
            self.assertEqual(state_snapshot(position), states[-1])

        self.assertEqual(
            state_snapshot(position),
            state_snapshot(Position.from_fen(START_FEN)),
        )

    def test_completed_and_stopped_searches_restore_the_root_position(self):
        cases = (
            ("completed", {"max_depth": 4}),
            ("expired", {"max_depth": 64, "deadline": time.perf_counter() - 1}),
            (
                "short_deadline",
                {"max_depth": 64, "deadline": time.perf_counter() + 0.001},
            ),
        )
        for name, limits in cases:
            with self.subTest(kind=name):
                position = Position.from_fen(START_FEN)
                before = state_snapshot(position)

                search(position, **limits)

                self.assertEqual(state_snapshot(position), before)

    def test_stop_callback_restores_the_root_position(self):
        position = Position.from_fen(START_FEN)
        before = state_snapshot(position)
        checks = [0]

        def stop_requested():
            checks[0] += 1
            return checks[0] >= 2

        search(position, 64, stop_requested=stop_requested)

        self.assertEqual(state_snapshot(position), before)


if __name__ == "__main__":
    unittest.main()
