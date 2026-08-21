# RoutePulse — Intelligent Route Optimization & EV-Aware Traffic Analytics

A professional Streamlit analytics workspace implementing the five core requirements in the supplied proposal: data acquisition, predictive analytics, route planning, EV-specific optimization, and real-time monitoring/visualization.

## UI / UX direction

The dashboard has been redesigned to follow the supplied visual reference:

- dark navy left sidebar with clear workspace navigation
- black/near-black main workspace
- navy analytical cards with high-contrast white text
- restrained blue/purple accent gradient used only for selected navigation and primary actions
- compact professional typography and consistent spacing
- full-width, readable traffic heatmap with exact-value table beside the network trend
- workflow aligned to the proposal rather than decorative dashboard sections

## Requirement coverage

| Proposal requirement | Implemented in this package | Dashboard area | Status |
|---|---|---|---|
| 1. Data Acquisition | Google Maps traffic when configured; OpenStreetMap/OSRM fallback; configurable historical CSV loader | Live Traffic | ✅ Implemented |
| 2. ML / Predictive Analytics | Random Forest regression baseline + PyTorch LSTM + GRU + Q-learning route/departure policy | ML Forecast + Route Planner | ✅ Implemented |
| 3. Route Planning Integration | Route/departure optimization, Google Maps navigation integration, scenario comparison, charging-stop recommendations | Route Planner | ✅ Implemented |
| 4. EV-specific Enhancements | Energy estimation, battery/range feasibility, dynamic charging suggestions, route/departure scenario simulation | EV Intelligence + Route Planner | ✅ Implemented |
| 5. Real-Time Monitoring & Visualization | Traffic KPIs, forecast chart/table, EV metrics, junction/hour heatmap, network demand trend | Dashboard + Live Traffic + Heatmap | ✅ Implemented |

## Architecture

```text
User / Trip Inputs
        ↓
Professional Streamlit Workspace
        ├── Live Traffic / Data Acquisition
        │      ├── Google Maps (when API key exists)
        │      └── OSM / OSRM / time-of-day fallback
        │
        ├── Historical Traffic Loader
        │      └── Required schema validation
        ↓
Predictive Analytics
        ├── Random Forest regression baseline
        ├── LSTM forecasting
        └── GRU forecasting
        ↓
Route Intelligence
        ├── Q-learning route/departure selection
        ├── Scenario simulation
        └── Google Maps navigation
        ↓
EV Optimization
        ├── Congestion-aware energy model
        ├── Battery/range feasibility
        └── Charging-stop ranking
        ↓
Decision Visualization
        ├── Dashboard
        ├── Live traffic monitor
        ├── ML forecast
        ├── EV intelligence
        └── Full-width traffic heatmap
```

## Quick start — Windows PowerShell

Open PowerShell in the project folder. If VS Code is already opened at `traffic-ev-analytics-main`, do **not** run `cd traffic-ev-analytics-main` again.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
streamlit run dashboard/app.py
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

If you want to avoid activation entirely:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

## Real-time Google Maps traffic

Set the API key before launching Streamlit:

```powershell
$env:GOOGLE_MAPS_API_KEY="YOUR_KEY_HERE"
streamlit run dashboard/app.py
```

The Google Cloud project must have the required Maps services and billing configured. Without a key, the app remains usable with OSRM/time-of-day fallback.

## Historical Kaggle dataset

The loader expects:

```text
junction_id, datetime, vehicle_count, temp_c, rain_mm, weather_main, is_holiday, is_weekend
```

The supplied project contains a **generated Kaggle-style CSV**, not a downloaded Kaggle dataset. For a final academic submission, replace `data/historical_traffic.csv` with the actual Kaggle dataset used in the report and retrain the models.

Optional CSV override:

```powershell
$env:HISTORICAL_TRAFFIC_CSV="C:\path\to\historical_traffic.csv"
```

Then:

```powershell
python src/forecasting.py
```

## Dashboard navigation

1. **Dashboard** — project overview, workflow and system status.
2. **Live Traffic** — real-time acquisition and congestion conditions.
3. **ML Forecast** — Random Forest baseline status plus LSTM/GRU forecasting.
4. **Route Planner** — Q-learning route/departure optimization, scenarios and Google Maps navigation.
5. **EV Intelligence** — energy, range and charging analysis.
6. **Traffic Heatmap** — readable junction/hour heatmap, exact-value table and network demand trend.
7. **Requirements** — direct mapping of every proposal requirement to the implementation.

## Validation performed on the package

- Python syntax validation completed for the redesigned dashboard.
- `python main.py` completed end-to-end using the offline fallback in the test environment.
- The dashboard requires the dependencies in `requirements.txt`; install them before running Streamlit.
