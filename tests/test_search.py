import unittest
from time import perf_counter

from chinese_chess.evaluation import evaluate_for_side
from chinese_chess.position import Position, START_FEN
from chinese_chess.rules import RuleHistory
from chinese_chess.search import (
    INFINITY,
    MATE_SCORE,
    MAX_EXTENSIONS_PER_LINE,
    MAX_QUIESCENCE_PLY,
    _Search,
    search,
)


def reference_quiescence(position, alpha, beta, ply, quiescence_ply=0):
    in_check = position.is_in_check(position.side)
    if quiescence_ply >= MAX_QUIESCENCE_PLY:
        return evaluate_for_side(position)

    moves = position.legal_moves()
    if not moves:
        return -MATE_SCORE + ply

    best = -INFINITY
    if not in_check:
        best = evaluate_for_side(position)
        if best >= beta:
            return best
        alpha = max(alpha, best)
        moves = [
            move
            for move in moves
            if position.piece_at(move.to_square) is not None
        ]

    for move in moves:
        undo = position.push(move)
        score = -reference_quiescence(
            position,
            -beta,
            -alpha,
            ply + 1,
            quiescence_ply + 1,
        )
        position.pop(undo)
        best = max(best, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            break
    return best


def reference_minimax(position, depth, alpha=-INFINITY, beta=INFINITY, ply=0):
    if depth == 0:
        return reference_quiescence(position, alpha, beta, ply)
    moves = position.legal_moves()
    if not moves:
        return -MATE_SCORE + ply

    best = -INFINITY
    for move in moves:
        undo = position.push(move)
        score = -reference_minimax(
            position,
            depth - 1,
            -beta,
            -alpha,
            ply + 1,
        )
        position.pop(undo)
        best = max(best, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            break
    return best


class SearchTests(unittest.TestCase):
    def test_move_order_uses_root_killer_and_history_scores(self):
        position = Position.from_fen(START_FEN)
        moves = [
            move
            for move in position.legal_moves()
            if position.piece_at(move.to_square) is None
        ]
        searcher = _Search()
        root_move = moves[1]
        killer_move = moves[2]
        history_move = moves[3]
        searcher.killers = [[killer_move, None]]
        searcher.history[history_move.piece][history_move.to_square] = 5_000

        ordered = searcher.order_moves(position, moves, 0, root_move)

        self.assertEqual(ordered[0], root_move)
        self.assertEqual(ordered[1], killer_move)
        self.assertEqual(ordered[2], history_move)

    def test_recapture_context_extends_the_reply_depth_and_records_its_square(self):
        position = Position.from_fen(
            "4k4/9/9/4P4/3r5/3R5/9/9/9/4K4 w - - 0 1"
        )
        capture = next(
            move
            for move in position.legal_moves()
            if position.piece_at(move.to_square) is not None
        )
        calls = []

        class RecordingSearch(_Search):
            def negamax(self, *args, **kwargs):
                depth = args[1]
                extensions_left = kwargs.get(
                    "extensions_left",
                    MAX_EXTENSIONS_PER_LINE,
                )
                recapture_square = kwargs.get("recapture_square")
                calls.append(
                    (
                        depth,
                        extensions_left,
                        recapture_square,
                    )
                )
                return super().negamax(*args, **kwargs)

        searcher = RecordingSearch()
        searcher.negamax(
            position,
            2,
            -INFINITY,
            INFINITY,
            0,
            extensions_left=1,
            recapture_square=capture.to_square,
        )

        self.assertIn(
            (
                2,
                0,
                capture.to_square,
            ),
            calls,
        )

    def test_transposition_table_reuses_an_exact_result(self):
        position = Position.from_fen(START_FEN)
        searcher = _Search()
        first_score, _ = searcher.negamax(
            position,
            2,
            -INFINITY,
            INFINITY,
            0,
        )
        nodes_after_first_search = searcher.nodes

        second_score, second_variation = searcher.negamax(
            position,
            2,
            -INFINITY,
            INFINITY,
            0,
        )

        self.assertEqual(second_score, first_score)
        self.assertEqual(second_variation, ())
        self.assertEqual(searcher.nodes, nodes_after_first_search + 1)

    def test_node_limit_is_deterministic(self):
        position = Position.from_fen(START_FEN)

        first = search(position, 64, node_limit=500)
        second = search(position, 64, node_limit=500)

        self.assertEqual(first.nodes, 500)
        self.assertEqual(first.best_move, second.best_move)
        self.assertEqual(first.score, second.score)
        self.assertEqual(first.depth, second.depth)

    def test_null_move_requires_depth_and_attacking_material(self):
        searcher = _Search()
        position = Position.from_fen(START_FEN)
        self.assertFalse(searcher.can_null_move(position, 3, 0))
        self.assertTrue(searcher.can_null_move(position, 4, 0))

        pawns_only = Position.from_fen(
            "4k4/9/9/9/9/4P4/9/9/9/4K4 w - - 0 1"
        )
        self.assertFalse(searcher.can_null_move(pawns_only, 3, 0))

        in_check = Position.from_fen(
            "4rk3/9/9/9/9/9/9/9/9/4K4 w - - 0 1"
        )
        self.assertFalse(searcher.can_null_move(in_check, 4, 0))

    def test_null_move_does_not_hide_a_forced_mate_at_depth_five(self):
        position = Position.from_fen(
            "r1bakabnr/7R1/9/p1p1C1p1p/9/9/"
            "P1c1P3P/C1N5B/4A4/1Rc1KA3 b - - 2 12"
        )

        result = search(position, 5)

        self.assertIsNotNone(result.best_move)
        self.assertNotEqual(result.best_move.coordinate(), "c0c1")

    def test_extensions_find_a_forcing_mate_within_base_depth_six(self):
        position = Position.from_fen(
            "r1baka1r1/4n4/2N1b4/p2RC3p/2P4n1/9/"
            "P3P1p1c/7RN/4A4/2BAK4 b - - 1 19"
        )
        before = position.fen()

        result = search(position, 6)

        self.assertIsNotNone(result.best_move)
        self.assertLess(result.score, -MATE_SCORE + 1_000)
        self.assertEqual(result.depth, 6)
        self.assertEqual(position.fen(), before)

    def test_full_window_search_keeps_a_late_quiet_mating_move(self):
        fen = (
            "r1bakabnr/7R1/9/p1p1C1p1p/2c6/9/"
            "P3P3c/2C5B/4N4/1RBAKA3 b - - 0 12"
        )
        root = Position.from_fen(fen)

        result = search(root, 6)

        self.assertIsNotNone(result.best_move)
        self.assertNotEqual(result.best_move.coordinate(), "i3i5")

        history = RuleHistory.from_fen(fen, ("i3i5",))
        after_retreat = history.rebuild_position()
        reply = search(after_retreat, 5, rule_history=history)
        self.assertGreaterEqual(reply.score, MATE_SCORE - 1_000)

    def test_depth_one_prefers_capturing_a_free_rook(self):
        position = Position.from_fen(
            "5k3/r8/9/9/9/R8/9/9/9/4K4 w - - 0 1"
        )
        result = search(position, 1)
        self.assertEqual(result.best_move.coordinate(), "a4a8")
        self.assertGreater(result.score, 0)

    def test_iterative_deepening_returns_largest_completed_depth(self):
        position = Position.from_fen(START_FEN)
        before = position.fen()
        result = search(position, 2)
        self.assertEqual(result.depth, 2)
        self.assertEqual(len(result.iterations), 2)
        self.assertEqual(result.iterations[-1].depth, 2)
        self.assertEqual(len(result.principal_variation), 2)
        self.assertEqual(position.fen(), before)
        self.assertGreater(result.nodes, 0)

    def test_alpha_beta_matches_full_minimax_with_quiescence_at_depth_two(self):
        search_position = Position.from_fen(START_FEN)
        reference_position = Position.from_fen(START_FEN)
        result = search(search_position, 2)
        expected = reference_minimax(reference_position, 2)
        self.assertEqual(result.score, expected)
        self.assertEqual(len(result.principal_variation), 2)

    def test_quiescence_continues_a_capture_sequence(self):
        position = Position.from_fen(
            "4k4/r8/4p4/9/r8/P8/9/4R4/9/4K4 w - - 0 1"
        )
        result = search(position, 1)
        self.assertGreaterEqual(len(result.principal_variation), 2)
        self.assertEqual(result.principal_variation[0].coordinate(), "a4a5")
        self.assertEqual(result.principal_variation[1].coordinate(), "a8a5")

    def test_position_with_no_legal_moves_is_a_loss(self):
        position = Position.from_fen(
            "3rkr3/9/9/9/9/9/9/9/9/4K4 w - - 0 1"
        )
        result = search(position, 1)
        self.assertIsNone(result.best_move)
        self.assertLess(result.score, -MATE_SCORE + 10)

    def test_expired_deadline_returns_a_legal_fallback(self):
        position = Position.from_fen(START_FEN)
        result = search(
            position,
            64,
            deadline=perf_counter() - 1,
        )
        self.assertEqual(result.depth, 0)
        self.assertIsNotNone(result.best_move)
        self.assertIn(result.best_move, position.legal_moves())

    def test_stop_callback_aborts_the_search(self):
        checks = [0]

        def stop_requested():
            checks[0] += 1
            return checks[0] >= 2

        result = search(
            Position.from_fen(START_FEN),
            64,
            stop_requested=stop_requested,
        )
        self.assertLess(result.depth, 64)
        self.assertIsNotNone(result.best_move)


if __name__ == "__main__":
    unittest.main()
