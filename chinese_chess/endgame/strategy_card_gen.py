from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import zlib
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

from chinese_chess.core import layout as L
from chinese_chess.core.layout import RED
from chinese_chess.core.position import Position
from chinese_chess.endgame.corpus import Corpus, load_all_corpora
from chinese_chess.endgame.strategy_cards import (
    CARD_PATH,
    Card,
    CardKey,
    DRAW,
    LOSS,
    CardResult,
    WIN,
    decode_cards,
)
from chinese_chess.endgame.suite import ENDGAME_CASES
from chinese_chess.paths import ENDGAME_SUPPLEMENTS_DIR


_MAGIC = b"XQSC2\x00\x00\x00"
_FELICITY_ILLEGAL = 10004
_FELICITY_MISSING = 10006


class Probe(NamedTuple):
    score: int
    moves: Tuple[Tuple[str, int], ...]


def _text_key(fen: str) -> Tuple[str, int]:
    fields = fen.split()
    return fields[0], 0 if fields[1] == "w" else 1


class FelicityOracle:
    """Offline adapter for the MIT-licensed Felicity Xiangqi prober."""

    def __init__(self, executable: Path, directory: Path) -> None:
        self.executable = executable
        self.directory = directory
        self.cache: Dict[Tuple[str, int], Probe] = {}

    def probes(self, positions: Sequence[Position]) -> List[Probe]:
        pending: Dict[Tuple[str, int], str] = {}
        for position in positions:
            fen = position.fen()
            key = _text_key(fen)
            if key not in self.cache:
                pending.setdefault(key, fen)
        if pending:
            with tempfile.TemporaryDirectory() as temporary:
                fen_file = Path(temporary) / "positions.fen"
                fen_file.write_text(
                    "\n".join(pending.values()) + "\n",
                    encoding="utf-8",
                )
                completed = subprocess.run(
                    [
                        str(self.executable),
                        "-d",
                        str(self.directory),
                        "-allmovescores",
                        "-fenfile",
                        str(fen_file),
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
            if completed.returncode:
                raise RuntimeError(
                    "Felicity probe failed: {}".format(completed.stderr.strip())
                )
            for block in re.split(r"Board to probe\n", completed.stdout)[1:]:
                lines = block.splitlines()
                key = _text_key(lines[0])
                score_match = re.search(r"(?:^|\n)score: (-?\d+),", block)
                if score_match is None:
                    raise RuntimeError("Felicity did not score {}".format(lines[0]))
                moves = tuple(
                    (coordinate, int(score))
                    for coordinate, score in re.findall(
                        r"after move (\S+), score: (-?\d+)",
                        block,
                    )
                )
                self.cache[key] = Probe(int(score_match.group(1)), moves)
        return [self.cache[_text_key(position.fen())] for position in positions]


class ProofSearchOracle:
    """Use explicit forced mates from a deeper native search as a proof source."""

    def __init__(self, depth: int) -> None:
        self.depth = depth
        self.cache: Dict[Tuple[str, int], Probe] = {}

    def probes(self, positions: Sequence[Position]) -> List[Probe]:
        from chinese_chess.search.searcher import _search_impl

        for position in positions:
            key = _text_key(position.fen())
            if key in self.cache:
                continue
            result = _search_impl(
                position,
                self.depth,
                backend="native",
                use_strategy_cards=False,
            )
            if result.mate_plies is None or result.score <= 0:
                raise ValueError("search did not prove a win at {}".format(position.fen()))
            if result.best_move is None:
                raise ValueError("proved win has no move at {}".format(position.fen()))
            remaining = max(result.mate_plies - 1, 0)
            self.cache[key] = Probe(
                10000 - result.mate_plies,
                ((result.best_move.coordinate(), -(10000 - remaining)),),
            )
        return [self.cache[_text_key(position.fen())] for position in positions]


def _key(position: Position) -> CardKey:
    side = 0 if position.side == RED else 1
    return position.fen().split()[0], side


def _after(position: Position, move) -> Position:
    child = Position.from_fen(position.fen())
    child.push(move)
    return child


def _move_by_coordinate(position: Position, coordinate: str):
    for move in position.legal_moves():
        if move.coordinate() == coordinate:
            return move
    raise ValueError(
        "oracle move {} is illegal in {}".format(coordinate, position.fen())
    )


def _has_attackers(position: Position) -> bool:
    for color in (L.RED, L.BLACK):
        base = color * L.PIECES_PER_SIDE
        for piece_type in (L.ROOK, L.HORSE, L.CANNON, L.PAWN):
            if position.pieces[base + piece_type]:
                return True
    return False


def _strategy(
    oracle: FelicityOracle,
    seed: Position,
    controller_color: int,
    *,
    allow_draw: bool,
) -> Dict[CardKey, Card]:
    cards: Dict[CardKey, Card] = {}
    seen: Set[CardKey] = set()
    origin: Dict[CardKey, Tuple[CardKey, str]] = {}
    frontier = [seed]
    while frontier:
        pending = [position for position in frontier if _key(position) not in seen]
        frontier = []
        controlled = []
        for position in pending:
            if position.side == controller_color:
                controlled.append(position)
                continue
            seen.add(_key(position))
            for move in position.legal_moves():
                frontier.append(_after(position, move))
        for position, probe in zip(controlled, oracle.probes(controlled)):
            key = _key(position)
            if key in seen:
                continue
            seen.add(key)
            outcome = probe.score
            # With no attacker left the prober reports "missing", while the game is a draw.
            if outcome == _FELICITY_MISSING and not _has_attackers(position):
                outcome = 0
            elif outcome >= _FELICITY_ILLEGAL:
                raise ValueError(
                    "oracle could not score position: {} {}".format(
                        position.fen(),
                        probe,
                    )
                )
            if outcome < 0 or (not allow_draw and outcome == 0):
                trace = [position.fen()]
                cursor = key
                while cursor in origin and len(trace) < 12:
                    cursor, description = origin[cursor]
                    trace.append(description)
                raise ValueError(
                    "controller cannot reach its goal at {}: {}".format(
                        position.fen(),
                        " <- ".join(trace),
                    )
                )
            moves = []
            for coordinate, child_score in probe.moves:
                move = _move_by_coordinate(position, coordinate)
                child = _after(position, move)
                if child_score == _FELICITY_MISSING and not _has_attackers(child):
                    child_score = 0
                elif child_score >= _FELICITY_ILLEGAL:
                    raise ValueError(
                        "oracle could not score {} in {}".format(
                            coordinate,
                            position.fen(),
                        )
                    )
                moves.append((coordinate, child_score, move, child))
            if outcome > 0:
                choices = [item for item in moves if item[1] < 0]
                if not choices:
                    raise ValueError(
                        "winning position has no winning move: {} {}".format(
                            position.fen(),
                            probe,
                        )
                    )
                # The losing child is negative and moves toward -10000 as mate gets closer.
                selected = min(choices, key=lambda item: (item[1], item[0]))
            else:
                choices = [item for item in moves if item[1] == 0]
                if not choices:
                    raise ValueError(
                        "drawing position has no drawing move: {} {}".format(
                            position.fen(),
                            probe,
                        )
                    )
                selected = min(choices, key=lambda item: item[0])
            move = selected[2]
            cards[key] = Card(
                (move.from_square, move.to_square),
                WIN if outcome > 0 else DRAW,
            )
            opponent = _after(position, move)
            for reply in opponent.legal_moves():
                child = _after(opponent, reply)
                origin.setdefault(
                    _key(child),
                    (key, "{} {}".format(selected[0], reply.coordinate())),
                )
                frontier.append(child)
    return cards


def _seed(name: str) -> Position:
    case = next(case for case in ENDGAME_CASES if case.name == name)
    return Position.from_fen(case.fen)


def _corpus_seed(number: int) -> Position:
    case = next(
        case
        for corpus in load_all_corpora()
        for case in corpus.cases
        if case.number == number
    )
    if case.book_result != "red":
        raise ValueError("corpus seed {} is not recorded as a red win".format(number))
    return Position.from_fen(case.initial_fen)


def _supplementary_cards(
    directory: Optional[Path] = None,
) -> Dict[CardKey, Card]:
    root = ENDGAME_SUPPLEMENTS_DIR if directory is None else directory
    if not root.is_dir():
        raise ValueError(
            "strategy card supplement directory is missing: {}".format(root)
        )
    result: Dict[CardKey, Card] = {}
    origins: Dict[CardKey, Path] = {}
    for path in sorted(root.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                "cannot read strategy card supplements: {}".format(path)
            ) from exc
        if not isinstance(payload, list):
            raise ValueError(
                "strategy card supplements must be a list: {}".format(path)
            )
        for raw in payload:
            if not isinstance(raw, dict):
                raise ValueError(
                    "strategy card supplement must be an object: {}".format(
                        path
                    )
                )
            try:
                fen = str(raw["fen"])
                coordinate = str(raw["move"])
                card_result = int(raw["result"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "invalid strategy card supplement in {}".format(path)
                ) from exc
            if card_result not in (LOSS, DRAW, WIN):
                raise ValueError(
                    "invalid strategy card supplement result in {}".format(
                        path
                    )
                )
            position = Position.from_fen(fen)
            move = _move_by_coordinate(position, coordinate)
            key = _key(position)
            card = Card(
                (move.from_square, move.to_square),
                CardResult(card_result),
            )
            previous = result.get(key)
            if previous is not None and previous != card:
                raise ValueError(
                    "conflicting strategy card supplements at {} in {} and {}".format(
                        key,
                        origins[key].name,
                        path.name,
                    )
                )
            result[key] = card
            origins.setdefault(key, path)
    return result


def _book_card_result(case, position: Position) -> CardResult:
    if case.book_result == "draw":
        return DRAW
    if (case.book_result == "red") == (position.side == RED):
        return WIN
    return LOSS


def corpus_guide_cards(corpus: Corpus) -> Dict[CardKey, Card]:
    result: Dict[CardKey, Card] = {}

    def add(position: Position, coordinate: str) -> None:
        move = _move_by_coordinate(position, coordinate)
        key = _key(position)
        card = Card(
            (move.from_square, move.to_square),
            _book_card_result(case, position),
        )
        previous = result.get(key)
        if previous is not None and previous != card:
            raise ValueError(
                "corpus case {} has conflicting choices at {}".format(
                    case.number,
                    position.fen(),
                )
            )
        result[key] = card

    for case in corpus.cases:
        for selected in case.selected_moves:
            position = Position.from_fen(selected.fen)
            add(position, selected.move)
        if case.guide_mainline:
            position = Position.from_fen(case.initial_fen)
            for coordinate in case.mainline:
                add(position, coordinate)
                move = _move_by_coordinate(position, coordinate)
                position.push(move)
    return result


def all_corpus_guide_cards() -> Dict[CardKey, Card]:
    result: Dict[CardKey, Card] = {}
    for corpus in load_all_corpora():
        for key, card in corpus_guide_cards(corpus).items():
            previous = result.get(key)
            if previous is not None and previous != card:
                raise ValueError(
                    "two corpus cases disagree on a card at {}".format(key)
                )
            result[key] = card
    return result


def overlay_cards(base: Dict[CardKey, Card]) -> Dict[CardKey, Card]:
    result = dict(base)
    result.update(all_corpus_guide_cards())
    result.update(_supplementary_cards())
    return result


def build_cards(
    oracle: FelicityOracle,
    proof_oracle: ProofSearchOracle,
) -> Dict[CardKey, Card]:
    result: Dict[CardKey, Card] = {}
    strategies = []
    for name in (
        "single_high_pawn_tactical_win_vs_single_advisor",
        "single_low_pawn_vs_bare_king",
        "single_pawn_tactical_win_vs_two_advisors",
        "two_pawns_tactical_win_vs_missing_advisor",
        "two_pawns_tactical_win_vs_two_elephants",
        "two_pawns_tactical_win_vs_advisor_elephant",
        "two_pawns_tactical_win_vs_two_advisors_elephant",
        "two_pawns_tactical_win_vs_advisor_two_elephants",
        "two_pawns_with_advisor_tactical_win_vs_missing_elephant",
        "two_pawns_with_advisor_tactical_win_vs_missing_advisor",
        "two_pawns_with_elephant_tactical_win_vs_missing_advisor",
        "two_pawns_with_advisor_elephant_tactical_win_vs_full_defense",
        "two_pawns_with_advisor_elephant_tactical_win_vs_missing_advisor",
    ):
        try:
            strategies.append(
                _strategy(oracle, _seed(name), RED, allow_draw=False)
            )
        except ValueError as exc:
            raise ValueError("{}: {}".format(name, exc)) from exc
    for number in (2, 7, 15, 80):
        try:
            strategies.append(
                _strategy(oracle, _corpus_seed(number), RED, allow_draw=False)
            )
        except ValueError as exc:
            raise ValueError("corpus case {}: {}".format(number, exc)) from exc
    for corpus in load_all_corpora():
        strategies.append(corpus_guide_cards(corpus))
    for name in (
        "single_high_pawn_vs_single_advisor",
        "single_bottom_pawn_vs_bare_king",
        "single_pawn_vs_two_advisors",
    ):
        seed = _seed(name)
        for controller in (RED, 1):
            try:
                strategies.append(
                    _strategy(oracle, seed, controller, allow_draw=True)
                )
            except ValueError as exc:
                raise ValueError("{}: {}".format(name, exc)) from exc
    try:
        strategies.append(
            _strategy(
                proof_oracle,
                _seed("two_high_pawns_tactical_win_vs_single_cannon_advisor_elephant"),
                RED,
                allow_draw=False,
            )
        )
    except ValueError as exc:
        raise ValueError("search-proven strategy: {}".format(exc)) from exc
    for cards in strategies:
        for key, card in cards.items():
            previous = result.get(key)
            if previous is not None and previous != card:
                raise ValueError("two strategies disagree on a card")
            result[key] = card
    result.update(_supplementary_cards())
    return result


def encode_cards(cards: Dict[CardKey, Card]) -> bytes:
    lines = []
    for (board, side), card in sorted(cards.items()):
        if card.result not in (LOSS, DRAW, WIN):
            raise ValueError("invalid strategy card result")
        source, target = card.move
        lines.append(
            "{}|{}|{}|{}|{}".format(
                board,
                side,
                source,
                target,
                card.result,
            )
        )
    payload = "\n".join(lines).encode("utf-8")
    return _MAGIC + zlib.compress(payload, level=9)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="生成策略卡库")
    parser.add_argument(
        "--felicity",
        type=Path,
        help="Felicity 原生探测程序；完整重建时必填",
    )
    parser.add_argument(
        "--oracle-dir",
        type=Path,
        help="Felicity 残局表目录；完整重建时必填",
    )
    parser.add_argument(
        "--overlay-on",
        type=Path,
        help="在现有卡库上叠加书谱选择和补充卡，不重跑完整表提取",
    )
    parser.add_argument("--output", default=str(CARD_PATH))
    args = parser.parse_args(argv)
    if args.overlay_on is not None:
        try:
            base = decode_cards(args.overlay_on.read_bytes())
        except (OSError, ValueError) as exc:
            parser.error("无法读取叠加卡库：{}".format(exc))
        cards = overlay_cards(base)
    else:
        if args.felicity is None or args.oracle_dir is None:
            parser.error("完整重建需要 --felicity 和 --oracle-dir")
        oracle = FelicityOracle(args.felicity, args.oracle_dir)
        cards = build_cards(oracle, ProofSearchOracle(depth=14))
    data = encode_cards(cards)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    print("cards", len(cards), "bytes", len(data), "->", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
