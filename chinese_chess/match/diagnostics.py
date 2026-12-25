from __future__ import annotations

from typing import List, Optional, Sequence

from chinese_chess.core.position import Position


class SearchTrace:
    __slots__ = (
        "history_prefix",
        "root_fen",
        "side",
        "max_depth",
        "time_limit",
        "info_lines",
        "best_move",
    )

    def __init__(
        self,
        history_prefix: Sequence[str],
        root_fen: str,
        side: int,
        max_depth: int,
        time_limit: float = 0.0,
    ) -> None:
        self.history_prefix = tuple(history_prefix)
        self.root_fen = root_fen
        self.side = side
        self.max_depth = max_depth
        self.time_limit = time_limit
        self.info_lines: List[str] = []
        self.best_move: Optional[str] = None

    def finish(self, best_move: str) -> None:
        self.best_move = best_move


def build_diagnostic_report(
    position: Position,
    history: Sequence[str],
    notation: Sequence[object],
    red_search_depth: int,
    black_search_depth: int,
    time_limit: float,
    traces: Sequence[SearchTrace],
    current_trace: Optional[SearchTrace] = None,
    rule_set: Optional[str] = None,
    rule_reason: Optional[str] = None,
    rule_loser: Optional[int] = None,
) -> str:
    side_names = ("red", "black")
    position_command = "position startpos"
    if history:
        position_command += " moves " + " ".join(history)

    lines = [
        "ChineseChess diagnostic snapshot v1",
        "fen: {}".format(position.fen()),
        "side: {}".format(side_names[position.side]),
        position_command,
        "settings:",
        "  red_max_depth: {}".format(red_search_depth),
        "  black_max_depth: {}".format(black_search_depth),
        "  move_time_limit_seconds: {:.1f}".format(time_limit),
        "moves:",
    ]
    if history:
        for index, coordinate in enumerate(history):
            cn_text = getattr(notation[index], "text", "")
            lines.append(
                "  {}. {} {} {}".format(
                    index + 1,
                    side_names[index % 2],
                    coordinate,
                    cn_text,
                ).rstrip()
            )
    else:
        lines.append("  none")

    if rule_set is not None:
        lines.extend(
            (
                "rules:",
                "  set: {}".format(rule_set),
                "  termination: {}".format(rule_reason or "none"),
                "  loser: {}".format(
                    side_names[rule_loser] if rule_loser is not None else "none"
                ),
            )
        )

    lines.append("searches:")
    all_traces = list(traces)
    if current_trace is not None:
        all_traces.append(current_trace)
    if not all_traces:
        lines.append("  none")
    for index, trace in enumerate(all_traces, 1):
        lines.extend(
            (
                "  search {}:".format(index),
                "    after_moves: {}".format(len(trace.history_prefix)),
                "    root_side: {}".format(side_names[trace.side]),
                "    max_depth: {}".format(trace.max_depth),
                "    move_time_limit_seconds: {:.1f}".format(trace.time_limit),
                "    root_fen: {}".format(trace.root_fen),
            )
        )
        if trace.info_lines:
            lines.extend("    {}".format(line) for line in trace.info_lines)
        else:
            lines.append("    no search reports")
        if trace.best_move is None:
            lines.append("    bestmove: <searching>")
        else:
            lines.append("    bestmove: {}".format(trace.best_move))
    return "\n".join(lines) + "\n"
