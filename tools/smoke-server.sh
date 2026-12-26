#!/bin/bash
# smoke-server.sh - end-to-end smoke test of the tuned m5n OpenAI server.
# Starts run-m5n-server.sh on PORT, waits for readiness, runs serve/test_chat.py, reports, stops.
# Usage: smoke-server.sh PORT   (any free loopback port of your choosing)
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
PORT="${1:?usage: smoke-server.sh PORT}"
MODEL=$HOME/ai/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
PY=$HOME/ai/strata/.venv/bin/python
LOG=$HOME/ai/bench-runs/m5n-gfx906-20261225/server-smoke.log

echo "== starting m5n server on :$PORT (log: $LOG)"
nohup bash "$HERE/run-m5n-server.sh" --model "$MODEL" --port "$PORT" --host 127.0.0.1 --alias nemo \
  > "$LOG" 2>&1 &
SRV=$!
echo "server pid $SRV"

# wait for readiness via /health (200 only once the engine finished loading; /v1/models answers
# 200 even while loading -> false ready). Up to ~120 s: engine load is 27-29 s + server/vocab startup.
for i in $(seq 1 60); do
  sleep 2
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "== server ready (engine loaded) after ~$((i*2)) s"; break
  fi
  if ! kill -0 "$SRV" 2>/dev/null; then echo "== server DIED during startup"; tail -20 "$LOG"; exit 1; fi
  if [ "$i" = 60 ]; then echo "== server not ready after 120 s"; tail -20 "$LOG"; kill "$SRV" 2>/dev/null; exit 1; fi
done

echo "== running test_chat.py"
"$PY" "$HERE/serve/test_chat.py" "$PORT"
RC=$?

echo "== stopping server ($SRV)"
kill "$SRV" 2>/dev/null
wait "$SRV" 2>/dev/null
echo "== smoke test rc=$RC"
exit $RC