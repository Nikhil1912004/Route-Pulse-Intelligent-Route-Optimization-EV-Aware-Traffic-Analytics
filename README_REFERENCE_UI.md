# RoutePulse — Reference UI Edition

This edition uses the supplied SmartTrack reference as the visual target:
- black main workspace
- dark navy left sidebar
- compact purple-to-blue navigation pills
- centered narrow content area
- dark grey hero panel
- dark navy two-column cards
- restrained gradients only for navigation/primary actions
- high-contrast readable text

## Run on Windows PowerShell

Open this folder in VS Code and run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

If `.venv` does not exist:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Do not type or paste the PowerShell prompt itself. Only paste the command after `>`.

## Requirements covered

1. Data acquisition: Google Maps when configured, OSM/OSRM fallback, historical traffic CSV loader.
2. Predictive analytics: Random Forest baseline, LSTM, GRU.
3. Route planning: Q-learning route/departure ranking, scenario validation, Google Maps navigation link.
4. EV enhancements: congestion-aware energy, battery/range feasibility, charging recommendations, scenario simulation.
5. Monitoring and visualization: real-time traffic KPIs, forecasts, EV metrics, full-width traffic heatmap and exact-value table.

## Historical dataset note

The supplied project contains a generated Kaggle-style historical CSV. For an academically accurate final submission, replace it with the actual Kaggle dataset named in the proposal and retrain the models.
