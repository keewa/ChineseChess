from __future__ import annotations

import importlib
import sys
from typing import Callable, Mapping, Optional, Sequence


_COMMANDS: Mapping[str, tuple[str, str]] = {
    "play": ("chinese_chess.ui.play_window:main", "陪玩界面"),
    "study": (
        "chinese_chess.study.cli:main",
        "棋局界面；加 --check 校验内置或指定棋局",
    ),
    "selfplay": ("chinese_chess.training.selfplay:main", "自对弈"),
    "resumable-selfplay": (
        "chinese_chess.training.resumable_selfplay:main",
        "可续跑自对弈",
    ),
    "server-jobs": (
        "chinese_chess.training.server_jobs:main",
        "服务器任务与对局",
    ),
    "scheduler": ("chinese_chess.training.scheduler:main", "训练任务调度"),
    "synthetic-openings": (
        "chinese_chess.training.synthetic_openings:main",
        "生成合成开局",
    ),
    "outcome-view": (
        "chinese_chess.training.outcome_view:main",
        "生成胜负训练视图",
    ),
    "nnue-train": ("chinese_chess.nnue.training:main", "训练 NNUE"),
    "nnue-diagnostics": (
        "chinese_chess.nnue.diagnostics:main",
        "NNUE 特征覆盖诊断",
    ),
    "nnue-probes": ("chinese_chess.nnue.probes:main", "NNUE 探针"),
    "search": ("chinese_chess.search.cli:main", "命令行搜索"),
    "opening-catalog": (
        "chinese_chess.openings.catalog:main",
        "整理 WXF 开局目录",
    ),
    "perft": ("chinese_chess.core.perft:main", "着法生成计数"),
    "benchmark": ("chinese_chess.search.benchmark:main", "搜索基准"),
    "inference-benchmark": (
        "chinese_chess.nnue.inference_benchmark:main",
        "推理与原生搜索基准",
    ),
    "match-report": (
        "chinese_chess.training.match_report:main",
        "汇总对局报告",
    ),
    "endgame-suite": (
        "chinese_chess.endgame.suite:main",
        "残局测试集静态评估",
    ),
    "endgame-playout": (
        "chinese_chess.endgame.playout:main",
        "残局对局诊断与基线",
    ),
    "endgame-corpus": (
        "chinese_chess.endgame.corpus:main",
        "核对或生成残局书谱清单",
    ),
    "endgame-wdl-gen": (
        "chinese_chess.endgame.wdl_gen:main",
        "生成残局胜负表",
    ),
    "ucci": ("chinese_chess.match.ucci:main", "UCCI 引擎"),
}


def _resolve(target: str) -> Callable[[Sequence[str]], int]:
    module_name, _, attribute = target.partition(":")
    module = importlib.import_module(module_name)
    return getattr(module, attribute)


def _usage() -> str:
    width = max(len(name) for name in _COMMANDS)
    lines = [
        "用法：py -m chinese_chess <命令> [参数]",
        "",
        "命令：",
    ]
    for name, (_, description) in _COMMANDS.items():
        lines.append("  {:<{}}  {}".format(name, width, description))
    lines.extend(
        (
            "",
            "各命令的参数见 py -m chinese_chess <命令> --help。",
        )
    )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] in ("-h", "--help"):
        print(_usage())
        return 0
    name, rest = arguments[0], arguments[1:]
    entry = _COMMANDS.get(name)
    if entry is None:
        print("未知命令：{}".format(name), file=sys.stderr)
        print(_usage(), file=sys.stderr)
        return 2
    program = sys.argv[0]
    sys.argv[0] = "chinese_chess {}".format(name)
    try:
        result = _resolve(entry[0])(rest)
    finally:
        sys.argv[0] = program
    return int(result or 0)


if __name__ == "__main__":
    raise SystemExit(main())
