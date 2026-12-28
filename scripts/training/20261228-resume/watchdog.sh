#!/usr/bin/env bash
set -u

BASE="/home/chengpeng/work/project/python/game/ChineseChess"
EXP="$BASE/local/runs/pipelines/20261228-resume"
PY="/home/chengpeng/work/project/python/game/ChineseChess-20261218-archive/.venv/bin/python"
INTERVAL="${WATCHDOG_INTERVAL:-900}"

mkdir -p "$EXP/pids"

is_alive() {
    local pid="$1"
    [ -n "$pid" ] || return 1
    kill -0 "$pid" 2>/dev/null || return 1
    local state
    state="$(awk '{print $3}' "/proc/$pid/stat" 2>/dev/null || true)"
    [ "$state" != "Z" ]
}

start_orchestrator() {
    cd "$BASE" || return 1
    setsid nohup "$PY" -u "$EXP/orchestrator.py" \
        >> "$EXP/orchestrator.out" 2>&1 < /dev/null &
    echo "$!" > "$EXP/orchestrator.pid"
}

while true; do
    now="$(date '+%Y-%m-%d %H:%M:%S')"
    pid="$(cat "$EXP/orchestrator.pid" 2>/dev/null || true)"
    alive="no"
    if is_alive "$pid"; then
        alive="yes"
    fi

    stale="unknown"
    if [ -f "$EXP/status.json" ]; then
        updated="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["updated"])' "$EXP/status.json" 2>/dev/null || true)"
        if [ -n "$updated" ]; then
            updated_epoch="$(date -d "$updated" +%s 2>/dev/null || echo 0)"
            now_epoch="$(date +%s)"
            stale="$((now_epoch - updated_epoch))"
        fi
    fi

    if [ "$alive" = "no" ]; then
        start_orchestrator
        pid="$(cat "$EXP/orchestrator.pid" 2>/dev/null || true)"
        echo "$now WATCHDOG_RESTART dead_or_missing pid=$pid" >> "$EXP/watchdog.log"
    elif [ "$stale" != "unknown" ] && [ "$stale" -gt 1800 ]; then
        derive_count="$(pgrep -fc 'chinese_chess outcome-view' 2>/dev/null || true)"
        if [ "${derive_count:-0}" -eq 0 ]; then
            kill "$pid" 2>/dev/null || true
            sleep 1
            start_orchestrator
            pid="$(cat "$EXP/orchestrator.pid" 2>/dev/null || true)"
            echo "$now WATCHDOG_RESTART stale=${stale}s pid=$pid" >> "$EXP/watchdog.log"
        fi
    fi

    train_count="$(pgrep -fc 'nnue-train' 2>/dev/null || true)"
    gen_count="$(pgrep -fc 'resumable-selfplay' 2>/dev/null || true)"
    match_count="$(pgrep -fc 'server-jobs comparison' 2>/dev/null || true)"
    load="$(cut -d' ' -f1-3 /proc/loadavg)"
    load1="$(cut -d' ' -f1 /proc/loadavg)"
    summary="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); g=d.get("generation") or {}; print("planned_train={} planned_match={} gen={} gen_workers={}".format(d.get("active_training"), d.get("active_match_workers"), g.get("key"), g.get("workers")))' "$EXP/status.json" 2>/dev/null || echo "status=missing")"
    low=""
    if awk -v value="$load1" 'BEGIN { exit !(value < 80) }'; then
        low=" LOW_LOAD"
    fi
    echo "$now orch=$alive stale=${stale}s train=${train_count:-0} gen=${gen_count:-0} match=${match_count:-0} $summary load=$load$low" >> "$EXP/watchdog.log"
    sleep "$INTERVAL"
done
