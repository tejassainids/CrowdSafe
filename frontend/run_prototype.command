#!/bin/bash
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "Starting CrowdSafe prototype..."

# Backend/CCTV: replay in short runs so the demo keeps producing live API data.
(
  while true; do
    PYTHONPATH="$ROOT" python3 scripts/run_live_cctv.py --max-frames 250
    sleep 1
  done
) &
BACKEND_LOOP=$!

python3 -m http.server 5500 --directory "$ROOT/frontend" >/tmp/crowdsafe_frontend.log 2>&1 &
FRONTEND_PID=$!

streamlit run dashboard/app.py --server.headless true >/tmp/crowdsafe_streamlit.log 2>&1 &
SIM_PID=$!

sleep 4
open "http://127.0.0.1:5500/index.html"

echo "CrowdSafe is running."
echo "Frontend:   http://127.0.0.1:5500"
echo "API:        http://127.0.0.1:8000/api/live-state"
echo "Simulation: http://127.0.0.1:8501"
echo ""
echo "Press Ctrl+C in this window to stop the prototype."

trap 'kill "$BACKEND_LOOP" "$FRONTEND_PID" "$SIM_PID" 2>/dev/null; exit 0' INT TERM
wait
