# CrowdSafe

## Canonical prevention demo

Run the deterministic simulation and prevention recommendation:

```powershell
python -m backend.demo
```

## MVP dashboard

Install dependencies and launch the Streamlit dashboard from the repository root:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

The dashboard visualizes the fixed, verified canonical scenario at t=100s. It is
not live data and does not modify the simulation or Prevention Engine.
