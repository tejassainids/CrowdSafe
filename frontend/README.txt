CrowdSafe frontend prototype

Files:
- index.html       Live Monitoring
- analysis.html    Analysis & Prediction
- response.html    Response & Simulation
- app.js           Shared API polling and UI updates
- style.css        Shared sober styling
- run_prototype.command  One-click launcher

Expected repo layout:
CrowdSafe/
  frontend/
  data/output/annotated-web.mp4
  scripts/run_live_cctv.py
  dashboard/app.py

The frontend API target is:
http://127.0.0.1:8000/api/live-state

The frontend server is:
http://127.0.0.1:5500

The simulation is:
http://127.0.0.1:8501
