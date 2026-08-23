#!/bin/bash

cd "$(dirname "$0")"

echo "Starting CrowdSafe..."

# Start FastAPI + CCTV pipeline
PYTHONPATH="$(pwd)" python3 scripts/run_live_cctv.py --max-frames 250 &
BACKEND_PID=$!

sleep 3

# Start frontend server on port 5500
python3 -m http.server 5500 &
FRONTEND_PID=$!

sleep 2

# Start Streamlit simulation
streamlit run dashboard/app.py --server.headless true &
SIMULATION_PID=$!

sleep 5

# Open the main CrowdSafe screen
open "http://localhost:5500/Live-monitoring.html"

echo ""
echo "======================================"
echo "      CrowdSafe Prototype Running"
echo "======================================"
echo "Frontend:   http://localhost:5500"
echo "API:        http://127.0.0.1:8000"
echo "Simulation: http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop everything."
echo "======================================"

trap 'kill $BACKEND_PID $FRONTEND_PID $SIMULATION_PID 2>/dev/null; exit' INT TERM

wait
