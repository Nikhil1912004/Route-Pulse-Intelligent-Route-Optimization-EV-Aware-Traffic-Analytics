"""
main.py
--------
Command-line demo that exercises the full pipeline end-to-end:
  1. Generate/load historical data
  2. Train regression + LSTM/GRU forecasting models (skips if already trained)
  3. Fetch a real-time traffic snapshot (Google Maps / OSM / fallback)
  4. Run the RL agent to pick the best route + departure time for an EV
  5. Simulate scenarios, estimate energy use, suggest charging stops
  6. Print a full trip plan

Run:
    python main.py
Then launch the visual dashboard separately:
    streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd
from data_acquisition import load_historical_data, HIST_CSV
from rl_agent import EVProfile
from route_planner import plan_trip


def ensure_historical_data():
    if not HIST_CSV.exists():
        print("No historical dataset found — generating synthetic Kaggle-style data...")
        import subprocess
        subprocess.run([sys.executable, "data/generate_historical_data.py"], check=True)


def ensure_models_trained():
    from forecasting import MODELS_DIR
    if not (MODELS_DIR / "lstm_junction1.pt").exists():
        print("No trained models found — training regression + LSTM + GRU "
              "(this happens once)...")
        import subprocess
        subprocess.run([sys.executable, "src/forecasting.py"], cwd=Path(__file__).parent, check=True)


def main():
    ensure_historical_data()
    ensure_models_trained()

    print("\n================= TRIP PLANNING DEMO =================\n")
    ev = EVProfile(battery_capacity_kwh=60, battery_pct=40, efficiency_kwh_per_km=0.18)
    plan = plan_trip(
        origin="Islamabad, Pakistan",
        destination="Rawalpindi, Pakistan",
        requested_departure=pd.Timestamp.now().floor("h") + pd.Timedelta(hours=1),
        ev=ev,
        distance_km_override=22,
    )

    print(f"Origin:                {plan.origin}")
    print(f"Destination:           {plan.destination}")
    print(f"Distance:              {plan.distance_km} km")
    print(f"Recommended route:     {plan.recommended_route}")
    print(f"Recommended departure: {plan.recommended_departure}")
    print(f"Estimated travel time: {plan.estimated_travel_time_min} min")
    print(f"Estimated energy use:  {plan.estimated_energy_kwh} kWh")
    print(f"Charging stops needed: {'None' if not plan.charging_stops else plan.charging_stops}")
    print(f"Live data source:      {plan.data_source}")
    print("\nTop alternative options:")
    for alt in plan.top_alternatives:
        print(f"  - {alt['route']:9s} depart {alt['departure_time']} (Q={alt['q_value']:.1f})")

    print("\nNext: run `streamlit run dashboard/app.py` for the interactive dashboard "
          "with congestion heatmaps and live EV metrics.")


if __name__ == "__main__":
    main()
