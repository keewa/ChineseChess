from typing import NamedTuple, Optional, Tuple

from chinese_chess.layout import RED


class RuleCase(NamedTuple):
    name: str
    fen: str
    moves: Tuple[str, ...]
    repetition_limit: int
    expected_reason: str
    expected_loser: Optional[int]
    source: str


ORANGE_SOURCE = (
    "https://github.com/danieltan1517/orange-xiangqi/blob/"
    "e30960b4924710dc0fb332bb4cb5955cc04cc1f3/tests.jai"
)
SYNTHETIC_SOURCE = "synthetic"

NEUTRAL_CYCLE = ("h0g2", "h9g7", "g2h0", "g7h9")
NATURAL_LIMIT_FEN = (
    "2c1kab2/4a4/4b4/9/9/9/P1p5P/2r1N1cC1/4A4/3ACK3 w - - 0 1"
)
NATURAL_LIMIT_MOVES = (
    "e2d4",
    "c2c1",
    "h2h1",
    "g2g1",
)
NATURAL_LIMIT_CYCLE = (
    "e1d2",
    "g1g0",
    "d2e1",
    "g0g1",
)

RULE_CASES = (
    RuleCase(
        "single_long_check_on_search_repetition",
        "c2a1k3/2c1a2R1/b6P1/8p/9/9/9/9/4K4/9 w - - 0 1",
        ("h8h9", "f9f8", "h9h8", "f8f9", "h8h9", "f9f8"),
        2,
        "long_check_loss",
        RED,
        ORANGE_SOURCE,
    ),
    RuleCase(
        "single_long_check_with_opponent_to_move",
        "c2a1k3/2c1a2R1/b6P1/8p/9/9/9/9/4K4/9 w - - 0 1",
        ("h8h9", "f9f8", "h9h8", "f8f9", "h8h9", "f9f8", "h9h8"),
        2,
        "long_check_loss",
        RED,
        ORANGE_SOURCE,
    ),
    RuleCase(
        "single_long_check_on_game_repetition",
        "c2a1k3/2c1a2R1/b6P1/8p/9/9/9/9/4K4/9 w - - 0 1",
        (
            "h8h9",
            "f9f8",
            "h9h8",
            "f8f9",
            "h8h9",
            "f9f8",
            "h9h8",
            "f8f9",
            "h8h9",
            "f9f8",
            "h9h8",
        ),
        3,
        "long_check_loss",
        RED,
        ORANGE_SOURCE,
    ),
    RuleCase(
        "mutual_long_check_on_search_repetition",
        "3akr3/5c3/1P2b4/4R4/9/9/9/9/9/4CK3 w - - 0 1",
        ("e6e7", "f8e8", "e7f7", "e8f8", "f7e7", "f8e8", "e7f7"),
        2,
        "mutual_check_draw",
        None,
        ORANGE_SOURCE,
    ),
    RuleCase(
        "mutual_long_check_on_game_repetition",
        "3akr3/5c3/1P2b4/4R4/9/9/9/9/9/4CK3 w - - 0 1",
        (
            "e6e7",
            "f8e8",
            "e7f7",
            "e8f8",
            "f7e7",
            "f8e8",
            "e7f7",
            "e8f8",
            "f7e7",
            "f8e8",
            "e7f7",
        ),
        3,
        "mutual_check_draw",
        None,
        ORANGE_SOURCE,
    ),
    RuleCase(
        "unclassified_chase_is_simplified_repetition_draw",
        "2c1kab2/4a4/4b4/9/9/9/P1p5P/2r1N1cC1/4A4/3ACK3 w - - 0 1",
        (
            "e2d4",
            "c2c1",
            "h2h1",
            "g2g1",
            "e1d2",
            "g1g0",
            "d2e1",
            "g0g1",
            "e1d2",
            "g1g0",
            "d2e1",
            "g0g1",
        ),
        3,
        "repetition_draw",
        None,
        ORANGE_SOURCE,
    ),
    RuleCase(
        "check_on_only_some_moves_is_not_long_check",
        "4ka3/2R1a4/C8/p7p/1P5n1/9/4n4/4B4/9/4K1B2 w - - 0 1",
        ("c8c9", "e8d9", "c9c8", "d9e8", "c8c9", "e8d9"),
        2,
        "repetition_draw",
        None,
        ORANGE_SOURCE,
    ),
    RuleCase(
        "synthetic_neutral_repetition",
        (
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/"
            "P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"
        ),
        NEUTRAL_CYCLE * 2,
        3,
        "repetition_draw",
        None,
        SYNTHETIC_SOURCE,
    ),
    RuleCase(
        "synthetic_natural_limit",
        NATURAL_LIMIT_FEN,
        NATURAL_LIMIT_MOVES
        + NATURAL_LIMIT_CYCLE
        * ((120 - len(NATURAL_LIMIT_MOVES)) // len(NATURAL_LIMIT_CYCLE)),
        999,
        "natural_limit_draw",
        None,
        SYNTHETIC_SOURCE,
    ),
)
