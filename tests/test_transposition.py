import unittest

from chinese_chess.position import Position, START_FEN
from chinese_chess.search import (
    INFINITY,
    MATE_SCORE,
    TT_EXACT,
    TT_LOWER,
    TT_UPPER,
    TRANSPOSITION_TABLE_SIZE,
    _Search,
    _TranspositionEntry,
)


TACTICAL_FEN = "5a3/3k5/3aR4/9/5r3/5h3/9/3A1A3/5K3/2EC2E2 w - - 0 1"


class ExactSearch(_Search):
    def can_null_move(self, position, depth, beta):
        return False


class NoTableSearch(ExactSearch):
    def probe(self, position):
        return None

    def store(
        self,
        position,
        depth,
        score,
        bound,
        best_move,
        ply,
        extensions_left=0,
        recapture_square=None,
    ):
        pass


class TranspositionTests(unittest.TestCase):
    def test_incremental_hash_survives_capture_null_move_and_undo(self):
        position = Position.from_fen(TACTICAL_FEN)
        original_hash = position.zobrist_hash
        capture = next(
            move
            for move in position.legal_moves()
            if position.piece_at(move.to_square) is not None
        )

        undo = position.push(capture)
        self.assertEqual(
            position.zobrist_hash,
            Position.from_fen(position.fen()).zobrist_hash,
        )
        undo_null = position.push_null()
        self.assertEqual(
            position.zobrist_hash,
            Position.from_fen(position.fen()).zobrist_hash,
        )
        position.pop_null(undo_null)
        position.pop(undo)

        self.assertEqual(position.zobrist_hash, original_hash)
        self.assertEqual(
            position.zobrist_hash,
            Position.from_fen(position.fen()).zobrist_hash,
        )

    def test_side_to_move_changes_the_hash(self):
        red = Position.from_fen(START_FEN)
        black = Position.from_fen(START_FEN.replace(" w ", " b "))

        self.assertNotEqual(red.zobrist_hash, black.zobrist_hash)

    def test_exact_lower_and_upper_entries_round_trip(self):
        position = Position.from_fen(START_FEN)
        move = position.legal_moves()[0]

        for bound in (TT_EXACT, TT_LOWER, TT_UPPER):
            with self.subTest(bound=bound):
                searcher = _Search()
                searcher.store(position, 3, 42, bound, move, 0)

                entry = searcher.probe(position)

                self.assertIsNotNone(entry)
                self.assertEqual(entry.key, position.zobrist_hash)
                self.assertEqual(entry.depth, 3)
                self.assertEqual(entry.score, 42)
                self.assertEqual(entry.bound, bound)
                self.assertEqual(entry.best_move, move)

    def test_mate_scores_are_adjusted_for_search_ply(self):
        position = Position.from_fen(START_FEN)
        searcher = _Search()

        for score in (MATE_SCORE - 5, -MATE_SCORE + 5):
            with self.subTest(score=score):
                searcher.store(position, 2, score, TT_EXACT, None, 7)
                entry = searcher.probe(position)

                self.assertIsNotNone(entry)
                self.assertEqual(
                    searcher._score_from_table(entry.score, 7),
                    score,
                )

        searcher.store(position, 2, 123, TT_EXACT, None, 7)
        entry = searcher.probe(position)
        self.assertEqual(entry.score, 123)
        self.assertEqual(searcher._score_from_table(entry.score, 3), 123)

    def test_bound_entries_only_cut_off_when_the_window_allows_it(self):
        position = Position.from_fen(START_FEN)

        for bound, cutting_window, searching_window in (
            (TT_LOWER, (0, 100), (0, 101)),
            (TT_UPPER, (100, 200), (99, 200)),
        ):
            with self.subTest(bound=bound):
                searcher = _Search()
                searcher.store(position, 2, 100, bound, None, 0)

                score, variation = searcher.negamax(
                    position,
                    2,
                    cutting_window[0],
                    cutting_window[1],
                    0,
                )
                self.assertEqual(score, 100)
                self.assertEqual(variation, ())
                self.assertEqual(searcher.nodes, 1)

                score, _ = searcher.negamax(
                    position,
                    2,
                    searching_window[0],
                    searching_window[1],
                    0,
                )
                self.assertNotEqual(searcher.nodes, 1)

    def test_shallow_exact_entries_are_not_used_for_a_deeper_search(self):
        position = Position.from_fen(START_FEN)
        searcher = _Search()
        searcher.store(position, 1, 999, TT_EXACT, None, 0)

        score, _ = searcher.negamax(position, 2, -INFINITY, INFINITY, 0)

        self.assertNotEqual(score, 999)
        self.assertGreater(searcher.nodes, 1)

    def test_entries_are_not_reused_with_a_different_extension_budget(self):
        position = Position.from_fen(START_FEN)
        searcher = _Search()
        searcher.store(
            position,
            2,
            999,
            TT_EXACT,
            None,
            0,
            extensions_left=0,
        )

        score, _ = searcher.negamax(position, 2, -INFINITY, INFINITY, 0)

        self.assertNotEqual(score, 999)
        self.assertGreater(searcher.nodes, 1)

    def test_entries_are_not_reused_with_a_different_recapture_square(self):
        position = Position.from_fen(START_FEN)
        searcher = _Search()
        searcher.store(
            position,
            2,
            999,
            TT_EXACT,
            None,
            0,
            extensions_left=0,
            recapture_square=0,
        )

        score, _ = searcher.negamax(
            position,
            2,
            -INFINITY,
            INFINITY,
            0,
            extensions_left=0,
            recapture_square=None,
        )

        self.assertNotEqual(score, 999)
        self.assertGreater(searcher.nodes, 1)

    def test_deeper_entries_replace_shallower_ones(self):
        position = Position.from_fen(START_FEN)
        searcher = _Search()
        searcher.store(position, 2, 10, TT_EXACT, None, 0)
        searcher.store(position, 1, 20, TT_EXACT, None, 0)
        self.assertEqual(searcher.probe(position).score, 10)

        searcher.store(position, 3, 30, TT_EXACT, None, 0)
        searcher.store(position, 3, 40, TT_LOWER, None, 0)

        entry = searcher.probe(position)
        self.assertEqual(entry.depth, 3)
        self.assertEqual(entry.score, 30)
        self.assertEqual(entry.bound, TT_EXACT)

    def test_a_colliding_entry_with_a_different_hash_is_never_reused(self):
        position = Position.from_fen(START_FEN)
        other_hash = position.zobrist_hash ^ 1
        index = position.zobrist_hash % TRANSPOSITION_TABLE_SIZE
        searcher = _Search()
        existing = _TranspositionEntry(
            other_hash,
            6,
            77,
            TT_EXACT,
            None,
        )
        searcher.transposition_table[index] = existing

        self.assertIsNone(searcher.probe(position))
        searcher.store(position, 3, 30, TT_EXACT, None, 0)
        self.assertEqual(searcher.transposition_table[index], existing)

    def test_search_result_matches_without_the_table_when_other_pruning_is_off(self):
        cases = (
            ("opening", START_FEN, 3),
            (
                "middlegame",
                "CRH1k1e2/3ca4/4ea3/9/2hr5/9/9/4E4/4A4/4KA3 w - - 0 1",
                3,
            ),
            ("tactical", TACTICAL_FEN, 4),
        )
        for name, fen, depth in cases:
            with self.subTest(case=name):
                cached = ExactSearch()
                uncached = NoTableSearch()

                cached_score, cached_variation = cached.negamax(
                    Position.from_fen(fen),
                    depth,
                    -INFINITY,
                    INFINITY,
                    0,
                )
                plain_score, plain_variation = uncached.negamax(
                    Position.from_fen(fen),
                    depth,
                    -INFINITY,
                    INFINITY,
                    0,
                )

                self.assertEqual(cached_score, plain_score)
                self.assertEqual(
                    tuple(move.coordinate() for move in cached_variation),
                    tuple(move.coordinate() for move in plain_variation),
                )
                self.assertLess(cached.nodes, uncached.nodes)


if __name__ == "__main__":
    unittest.main()
