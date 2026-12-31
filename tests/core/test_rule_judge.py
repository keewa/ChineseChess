import unittest

from chinese_chess.core.layout import RED
from chinese_chess.core.position import Position, START_FEN
from chinese_chess.core.rules import (
    GAME_REPETITION_LIMIT,
    LONG_CHASE_LOSS,
    MUTUAL_LONG_ATTACK_DRAW,
    NATURAL_LIMIT_DRAW,
    NATURAL_LIMIT_PLIES,
    NO_LEGAL_MOVES,
    RuleHistory,
    RuleDecision,
    judge_simplified_rules,
)
from chinese_chess.match.session import MatchSession
from tests.rule_cases import RULE_CASES


def record_moves(history, position, coordinates):
    for coordinate in coordinates:
        move = next(
            move
            for move in position.legal_moves()
            if move.coordinate() == coordinate
        )
        captured = position.piece_at(move.to_square)
        position.push(move)
        history.record_move(position, move, captured)


class SimplifiedRuleJudgeTests(unittest.TestCase):
    def test_no_decision_before_a_rule_threshold(self):
        case = next(
            case for case in RULE_CASES
            if case.name == "unclassified_chase_is_simplified_repetition_draw"
        )
        history = RuleHistory.from_fen(case.fen, case.moves[:2])

        self.assertIsNone(
            judge_simplified_rules(
                history.rebuild_position(),
                history,
                GAME_REPETITION_LIMIT,
            )
        )

    def test_capture_age_ignores_pawn_moves_and_resets_only_on_capture(self):
        position = Position.from_fen(START_FEN)
        history = RuleHistory(position)
        record_moves(history, position, ("a3a4", "a6a5"))
        self.assertEqual(history.plies_since_capture, 2)

        captured = Position.from_fen(
            "5k3/r8/9/9/9/R8/9/9/9/4K4 w - - 0 1"
        )
        capture_history = RuleHistory(captured)
        record_moves(capture_history, captured, ("a4a8",))
        self.assertEqual(capture_history.plies_since_capture, 0)

    def test_null_move_excludes_earlier_history_from_repetition(self):
        position = Position.from_fen(START_FEN)
        history = RuleHistory(position)
        record_moves(
            history,
            position,
            ("h0g2", "h9g7", "g2h0", "g7h9"),
        )
        self.assertEqual(history.occurrences(), (0, 4))

        undo_null = position.push_null()
        history.record_null(position, RED)
        self.assertEqual(history.occurrences(), ())

        history.pop()
        position.pop_null(undo_null)
        self.assertEqual(history.occurrences(), (0, 4))

    def test_simplified_natural_limit_uses_one_hundred_twenty_plies(self):
        case = next(
            case for case in RULE_CASES
            if case.name == "unclassified_chase_is_simplified_repetition_draw"
        )
        opening = case.moves[:4]
        cycle = tuple(case.moves[4:8])
        moves = opening + cycle * ((NATURAL_LIMIT_PLIES - len(opening)) // 4)
        history = RuleHistory.from_fen(case.fen, moves)
        position = history.rebuild_position()

        self.assertEqual(len(history), NATURAL_LIMIT_PLIES)
        decision = judge_simplified_rules(position, history, 999)

        self.assertIsNotNone(decision)
        self.assertEqual(decision.reason, NATURAL_LIMIT_DRAW)
        self.assertTrue(decision.is_draw)
        self.assertIsNone(
            judge_simplified_rules(
                position,
                history,
                999,
                natural_limit_enabled=False,
            )
        )

    def test_no_legal_moves_takes_priority_over_natural_limit(self):
        position = Position.from_fen("3rkr3/9/9/9/9/9/9/9/9/4K4 w - - 0 1")
        history = RuleHistory(position)
        history._capture_age = NATURAL_LIMIT_PLIES

        decision = judge_simplified_rules(position, history, 3)

        self.assertIsNotNone(decision)
        self.assertEqual(decision.reason, NO_LEGAL_MOVES)
        self.assertEqual(decision.loser, position.side)

    def test_mismatched_position_and_history_is_rejected(self):
        root = Position.from_fen(START_FEN)
        history = RuleHistory(root)
        other = Position.from_fen(START_FEN.replace(" w ", " b "))

        with self.assertRaises(ValueError):
            judge_simplified_rules(other, history, 3)

    def test_simplified_attack_results_have_clear_status_text(self):
        session = MatchSession.__new__(MatchSession)

        self.assertEqual(
            session._rule_status(
                RuleDecision(LONG_CHASE_LOSS, RED)
            ),
            "红方长捉，判负",
        )
        self.assertEqual(
            session._rule_status(
                RuleDecision(MUTUAL_LONG_ATTACK_DRAW, None)
            ),
            "双方长打，和棋",
        )


if __name__ == "__main__":
    unittest.main()
