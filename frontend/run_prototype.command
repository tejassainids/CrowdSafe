#!/bin/bash

cd "$(dirname "$0")/.."

echo ""
echo "======================================"
echo "       Starting CrowdSafe"
echo "======================================"
echo ""

# Start FastAPI + CCTV pipeline
PYTHONPATH="$(pwd)" python3 scripts/run_live_cctv.py --max-frames 250 &
BACKEND_PID=$!

sleep 3

# Start frontend server
python3 -m http.server 5500 --directory frontend &
FRONTEND_PID=$!

sleep 2

# Start Simulation 2.0
python3 -m streamlit run dashboard/app.py --server.headless true &
SIMULATION_PID=$!

sleep 5

# Open CrowdSafe
open "http://127.0.0.1:5500/index.html"

echo ""
echo "======================================"
echo "        CrowdSafe is Running"
echo "======================================"
echo ""
echo "Frontend:   http://127.0.0.1:5500"
echo "API:        http://127.0.0.1:8000"
echo "Simulation: http://127.0.0.1:8501"
echo ""
echo "Press Ctrl+C to stop everything."
echo "======================================"
echo ""

cleanup() {
    echo ""
    echo "Stopping CrowdSafe..."

    kill "$BACKEND_PID" 2>/dev/null
    kill "$FRONTEND_PID" 2>/dev/null
    kill "$SIMULATION_PID" 2>/dev/null

    exit 0
}

trap cleanup INT TERM

wait