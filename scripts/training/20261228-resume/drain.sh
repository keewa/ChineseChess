#!/usr/bin/env bash
set -u

BASE="/home/chengpeng/work/project/python/game/ChineseChess"
EXP="$BASE/local/runs/pipelines/20261228-resume"
PY="/home/chengpeng/work/project/python/game/ChineseChess-20261218-archive/.venv/bin/python"
JOB="$BASE/local/runs/training/20261230-d4-c22-teacher-full-s202612302"
LOG="$EXP/drain.log"

{
    echo "$(date '+%Y-%m-%d %H:%M:%S') DRAIN_START grace=420s"
    pgrep -f 'chinese_chess resumable-selfplay' > "$EXP/drain-gen.targets" || true
    pgrep -f 'chinese_chess server-jobs comparison' > "$EXP/drain-match.targets" || true
    pgrep -f 'chinese_chess nnue-train' > "$EXP/drain-train.targets" || true
    echo "targets gen=$(wc -l < "$EXP/drain-gen.targets") match=$(wc -l < "$EXP/drain-match.targets") train=$(wc -l < "$EXP/drain-train.targets")"
} >> "$LOG"

sleep 420

{
    echo "$(date '+%Y-%m-%d %H:%M:%S') DRAIN_STOP_BEGIN"
    if [ -f "$JOB/control.json" ]; then
        "$PY" -m chinese_chess server-jobs set-workers "$JOB" 0 \
            >> "$LOG" 2>&1 || true
    fi
} >> "$LOG"

sleep 45

for pid in $(cat "$EXP/drain-gen.targets" 2>/dev/null); do
    if kill -0 "$pid" 2>/dev/null; then
        kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    fi
done

for pid in $(cat "$EXP/drain-match.targets" 2>/dev/null); do
    if kill -0 "$pid" 2>/dev/null; then
        kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    fi
done

for pid in $(cat "$EXP/drain-train.targets" 2>/dev/null); do
    if kill -0 "$pid" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null || true
    fi
done

sleep 6

{
    echo "$(date '+%Y-%m-%d %H:%M:%S') DRAIN_DONE"
    echo "remaining_train=$(pgrep -fc 'chinese_chess nnue-train' 2>/dev/null || true)"
    echo "remaining_gen=$(pgrep -fc 'chinese_chess resumable-selfplay' 2>/dev/null || true)"
    echo "remaining_match=$(pgrep -fc 'chinese_chess server-jobs comparison' 2>/dev/null || true)"
    echo "orchestrator_alive=$(kill -0 $(cat "$EXP/orchestrator.pid") 2>/dev/null && echo yes || echo no)"
    echo "watchdog_alive=$(kill -0 $(cat "$EXP/watchdog.pid") 2>/dev/null && echo yes || echo no)"
} >> "$LOG"
