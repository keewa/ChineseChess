from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, List, NamedTuple, Optional, Sequence, Tuple

from chinese_chess.core.evaluation import BASELINE_EVALUATOR, Evaluator
from chinese_chess.core.layout import RED
from chinese_chess.core.position import Position
from chinese_chess.core.rules import (
    GAME_REPETITION_LIMIT,
    NO_LEGAL_MOVES,
    RuleHistory,
    judge_simplified_rules,
)
from ..search import MATE_POLICY_FIRST, Searcher, search
from .corpus import load_corpus
from .suite import ENDGAME_CASES, EndgameCase


MAX_PLIES_LIMIT = 400
SESSION_ACTIVE_TRANSPOSITION_SIZE_LOG = 18


class PlayResult(NamedTuple):
    case: str
    expected: str
    winner: Optional[str]
    reason: str
    plies: int
    moves: Sequence[str]

    @property
    def passed(self) -> bool:
        if self.expected == "draw":
            return self.winner is None
        return self.winner == self.expected


def play_case(
    case: EndgameCase,
    depth: int,
    backend: Optional[str] = None,
    max_plies: int = MAX_PLIES_LIMIT,
    *,
    evaluator: Evaluator = BASELINE_EVALUATOR,
    threads: int = 1,
    session: bool = False,
) -> PlayResult:
    if threads < 1:
        raise ValueError("threads must be at least 1")
    position = Position.from_fen(case.fen)
    history = RuleHistory(position)
    searcher = (
        Searcher(
            evaluator=evaluator,
            backend=backend,
            threads=threads,
            avoid_repetition=True,
        )
        if session
        else None
    )
    moves: List[str] = []
    winner: Optional[str] = None
    reason = "max_plies"
    for _ in range(max_plies):
        if not position.legal_moves():
            winner = "black" if position.side == RED else "red"
            reason = NO_LEGAL_MOVES
            break
        if searcher is not None:
            result = searcher.search(
                position,
                depth,
                rule_history=history,
                mate_policy=MATE_POLICY_FIRST,
                active_transposition_size_log=(
                    SESSION_ACTIVE_TRANSPOSITION_SIZE_LOG
                ),
            )
        else:
            result = search(
                position,
                depth,
                backend=backend,
                rule_history=history,
                evaluator=evaluator,
                threads=threads,
                avoid_repetition=True,
            )
        move = result.best_move
        if move is None:
            winner = "black" if position.side == RED else "red"
            reason = NO_LEGAL_MOVES
            break
        captured = position.piece_at(move.to_square)
        position.push(move)
        history.record_move(position, move, captured)
        moves.append(move.coordinate())
        decision = judge_simplified_rules(
            position,
            history,
            GAME_REPETITION_LIMIT,
        )
        if decision is not None:
            reason = decision.reason
            if decision.loser is None:
                winner = None
            else:
                winner = "black" if decision.loser == RED else "red"
            break
    return PlayResult(case.name, case.expected, winner, reason, len(moves), moves)


def _clear_card_caches() -> None:
    from chinese_chess.endgame import strategy_cards
    from chinese_chess.search import native_backend

    strategy_cards.cards.cache_clear()
    strategy_cards._native_table_data.cache_clear()
    native_backend._native_strategy_cards.cache_clear()


@contextmanager
def _using_cards(path: Optional[Path]) -> Iterator[None]:
    if path is None:
        yield
        return
    from chinese_chess.endgame import strategy_cards

    original = strategy_cards.CARD_PATH
    strategy_cards.CARD_PATH = path
    _clear_card_caches()
    try:
        yield
    finally:
        strategy_cards.CARD_PATH = original
        _clear_card_caches()


def _resolve_evaluator(
    name: str,
    nnue_model: Optional[Path],
) -> Evaluator:
    if name == "baseline":
        if nnue_model is not None:
            raise ValueError("--nnue-model 只能和 --evaluator nnue 一起使用")
        return BASELINE_EVALUATOR
    from chinese_chess.nnue import NNUEEvaluator, load_model
    from chinese_chess.paths import DEFAULT_NNUE_MODEL

    model_path = DEFAULT_NNUE_MODEL if nnue_model is None else nnue_model
    if not model_path.is_file():
        raise ValueError("找不到 NNUE 模型：{}".format(model_path))
    return NNUEEvaluator(load_model(model_path))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="残局完整对局诊断")
    parser.add_argument(
        "--depth",
        type=int,
        default=8,
        help="每步固定搜索深度",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "python", "native"),
        default=None,
        help="搜索实现",
    )
    parser.add_argument(
        "--max-plies",
        type=int,
        default=MAX_PLIES_LIMIT,
        help="达到本次半回合数后停止对局",
    )
    parser.add_argument(
        "--moves",
        action="store_true",
        help="输出完整着法序列",
    )
    parser.add_argument(
        "--case",
        help="只运行一个内置测试集用例",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        help="使用有出处的残局书谱清单",
    )
    parser.add_argument(
        "--number",
        dest="case_numbers",
        type=int,
        action="append",
        help="只运行清单中的一个局号，可重复指定",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="搜索线程数，默认 1",
    )
    parser.add_argument(
        "--evaluator",
        choices=("baseline", "nnue"),
        default="baseline",
        help="评估器，默认传统评估",
    )
    parser.add_argument(
        "--nnue-model",
        type=Path,
        help="NNUE 模型路径，默认使用当前分发模型",
    )
    parser.add_argument(
        "--session",
        action="store_true",
        help="跨回合复用搜索器和置换表；多线程诊断应开启",
    )
    parser.add_argument(
        "--cards",
        type=Path,
        help="改用候选策略卡文件，不覆盖分发卡库",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="不逐局输出，只打印汇总",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="以 JSON 输出配置、逐局结果和汇总",
    )
    parser.add_argument(
        "--fail-on-failure",
        action="store_true",
        help="存在失败用例时返回非零退出码",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.depth < 1:
        raise SystemExit("depth must be at least 1")
    if args.max_plies < 1:
        raise SystemExit("max plies must be at least 1")
    if args.threads < 1:
        raise SystemExit("threads must be at least 1")
    if args.case is not None and args.case_numbers:
        parser.error("--case 和 --number 不能同时使用")
    if args.case_numbers and args.corpus is None:
        parser.error("--number 必须和 --corpus 一起使用")
    if args.cards is not None and not args.cards.is_file():
        parser.error("找不到候选卡库：{}".format(args.cards))
    try:
        evaluator = _resolve_evaluator(args.evaluator, args.nnue_model)
    except ValueError as exc:
        parser.error(str(exc))
    if args.corpus is not None:
        if args.case is not None:
            raise SystemExit("--corpus and --case cannot be combined")
        corpus = load_corpus(args.corpus)
        selected_numbers = set(args.case_numbers or ())
        known_numbers = {case.number for case in corpus.cases}
        unknown = sorted(selected_numbers - known_numbers)
        if unknown:
            raise SystemExit(
                "unknown corpus case: " + " ".join(map(str, unknown))
            )
        rows: List[Tuple[Optional[int], EndgameCase]] = [
            (
                case.number,
                EndgameCase(
                    case.title,
                    corpus.identifier,
                    case.initial_fen,
                    case.book_result,
                ),
            )
            for case in corpus.cases
            if not selected_numbers or case.number in selected_numbers
        ]
    else:
        if args.case is not None and args.case not in {
            case.name for case in ENDGAME_CASES
        }:
            raise SystemExit("unknown case: {}".format(args.case))
        rows = [
            (None, case)
            for case in ENDGAME_CASES
            if args.case is None or case.name == args.case
        ]
    passed = 0
    failed: List[str] = []
    records = []
    if not args.json_output:
        print(
            "depth {} max_plies {} threads {} evaluator {} session {}".format(
                args.depth,
                args.max_plies,
                args.threads,
                args.evaluator,
                "yes" if args.session else "no",
            )
        )
        if args.cards is not None:
            print("cards {}".format(args.cards))
    with _using_cards(args.cards):
        for number, case in rows:
            started = time.perf_counter()
            result = play_case(
                case,
                args.depth,
                backend=args.backend,
                max_plies=args.max_plies,
                evaluator=evaluator,
                threads=args.threads,
                session=args.session,
            )
            elapsed = time.perf_counter() - started
            outcome = result.winner if result.winner is not None else "draw"
            status = "pass" if result.passed else "fail"
            if result.passed:
                passed += 1
            else:
                failed.append(case.name)
            record = {
                "case": case.name,
                "corpus_case": number,
                "expected": case.expected,
                "outcome": outcome,
                "reason": result.reason,
                "plies": result.plies,
                "time": elapsed,
                "passed": result.passed,
            }
            if args.moves:
                record["moves"] = list(result.moves)
            records.append(record)
            if not args.json_output and not args.summary_only:
                print(
                    "{} expected {} outcome {} reason {} plies {} time {:.2f} s {}".format(
                        case.name,
                        case.expected,
                        outcome,
                        result.reason,
                        result.plies,
                        elapsed,
                        status,
                    )
                )
                if args.moves:
                    print("  " + " ".join(result.moves))
    summary = {
        "cases": len(rows),
        "passed": passed,
        "failed": len(failed),
        "failed_cases": failed,
    }
    if args.json_output:
        print(
            json.dumps(
                {
                    "config": {
                        "depth": args.depth,
                        "backend": args.backend,
                        "max_plies": args.max_plies,
                        "threads": args.threads,
                        "evaluator": args.evaluator,
                        "session": args.session,
                        "cards": (
                            None if args.cards is None else str(args.cards)
                        ),
                    },
                    "results": records,
                    "summary": summary,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1 if args.fail_on_failure and failed else 0
    print(
        "summary cases {} passed {} failed {}".format(
            len(rows),
            passed,
            len(failed),
        )
    )
    if failed:
        print("failed " + " ".join(failed))
    return 1 if args.fail_on_failure and failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
