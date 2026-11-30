#!/usr/bin/env bash
# Daily Transcriber fetch on the box. No LLM summary. Transcripts land in
# gitignored transcripts/. Pass --frames to also keep stills from the video.
# Logs -> local/logs/. JSON summary -> stdout and local/last_run.json.
#
# Usage:
#   ./run_daily.sh [extra `transcriber run` args, e.g. --limit 20 --since 72]
#   ./run_daily.sh --frames
#   ./run_daily.sh --mark-digested VIDEO_ID [VIDEO_ID ...]
set -uo pipefail
APP="$(cd "$(dirname "$0")" && pwd)"
cd "$APP"
# shellcheck disable=SC1091
source "$APP/.venv/bin/activate"
if [[ "${1:-}" == "--mark-digested" ]]; then
  exec python "$APP/local/daily_summary.py" "$@"
fi
mkdir -p "$APP/local/logs"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="$APP/local/logs/run-$TS.log"
SNAP="$APP/local/logs/seen-before-$TS.json"
cp "$APP/state/seen.json" "$SNAP" 2>/dev/null || echo '{"videos":{}}' > "$SNAP"
ARGS=("$@")
[[ ${#ARGS[@]} -eq 0 ]] && ARGS=(--limit 20)
transcriber --config "$APP/config.yaml" run --no-summarize --save-transcripts "${ARGS[@]}" >"$LOG" 2>&1
RC=$?   # 0 = all ok, 1 = some video/RSS failed (still saved the rest), 2 = config/lock error
python "$APP/local/daily_summary.py" "$SNAP" "$RC" "$LOG" | tee "$APP/local/last_run.json"
rm -f "$SNAP"
find "$APP/local/logs" -name 'run-*.log' -mtime +30 -delete 2>/dev/null
find "$APP/local/logs" -name 'seen-before-*.json' -mtime +2 -delete 2>/dev/null
exit $(( RC == 2 ? 2 : 0 ))
