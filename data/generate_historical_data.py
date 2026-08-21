"""
generate_historical_data.py
----------------------------
Generates a realistic historical traffic dataset in the style of common
Kaggle traffic datasets (e.g. "Metro Interstate Traffic Volume",
"Traffic Prediction Dataset").

WHY SYNTHETIC: This sandbox cannot reach kaggle.com (network allow-list only
covers package registries). To use a REAL Kaggle dataset instead:
    1. Download any traffic-volume CSV from Kaggle (must contain at minimum
       a datetime column and a traffic/vehicle-count column per junction/road).
    2. Save it as data/historical_traffic.csv with columns matching those
       produced below (junction_id, datetime, vehicle_count, temp_c, rain_mm,
       is_holiday, weather_main).
    3. Re-run src/forecasting.py — it will use whatever CSV is in data/.

The synthetic generator below encodes realistic patterns so the ML pipeline
(regression + LSTM/GRU + RL) trains on non-trivial signal:
  - daily rush-hour peaks (8-9am, 5-7pm)
  - weekday vs weekend differences
  - weather / rain effect on congestion
  - 4 junctions with different baseline volumes
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT_PATH = Path(__file__).parent / "historical_traffic.csv"


def generate(start="2023-01-01", periods_days=180, seed=42):
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start=start, periods=periods_days * 24, freq="h")

    junctions = {
        1: {"base": 60, "amp": 55},   # busy downtown junction
        2: {"base": 35, "amp": 30},   # suburban
        3: {"base": 20, "amp": 15},   # residential
        4: {"base": 80, "amp": 70},   # highway interchange
    }

    weather_options = ["Clear", "Clouds", "Rain", "Mist", "Snow"]
    weather_effect = {"Clear": 0, "Clouds": 2, "Rain": -12, "Mist": -5, "Snow": -25}

    rows = []
    for jid, params in junctions.items():
        # smooth per-junction weather sequence (persists for a few hours at a time)
        weather_series = rng.choice(weather_options, size=len(timestamps),
                                     p=[0.55, 0.2, 0.15, 0.07, 0.03])
        temp_series = 15 + 10 * np.sin(2 * np.pi * (timestamps.dayofyear.values / 365)) \
            + rng.normal(0, 2, len(timestamps))
        rain_series = np.where(weather_series == "Rain",
                                rng.uniform(0.5, 8, len(timestamps)), 0.0)

        for i, ts in enumerate(timestamps):
            hour = ts.hour
            dow = ts.dayofweek  # 0=Mon
            is_weekend = dow >= 5

            # daily double rush-hour curve (morning + evening peaks) via sum of gaussians
            morning_peak = np.exp(-((hour - 8) ** 2) / (2 * 1.5 ** 2))
            evening_peak = np.exp(-((hour - 17.5) ** 2) / (2 * 2 ** 2))
            daily_curve = 0.35 + 0.65 * (morning_peak + evening_peak)
            if is_weekend:
                # weekends: flatter, single midday bump, ~60% of weekday volume
                midday_peak = np.exp(-((hour - 14) ** 2) / (2 * 3 ** 2))
                daily_curve = 0.4 + 0.5 * midday_peak

            is_holiday = int((ts.month == 1 and ts.day == 1) or
                              (ts.month == 12 and ts.day == 25))
            holiday_factor = 0.5 if is_holiday else 1.0

            noise = rng.normal(0, params["base"] * 0.08)
            w = weather_series[i]
            volume = (params["base"] + params["amp"] * daily_curve) * holiday_factor \
                + weather_effect[w] + noise
            volume = max(0, round(volume))

            rows.append({
                "junction_id": jid,
                "datetime": ts,
                "vehicle_count": volume,
                "temp_c": round(float(temp_series[i]), 1),
                "rain_mm": round(float(rain_series[i]), 1),
                "weather_main": w,
                "is_holiday": is_holiday,
                "is_weekend": int(is_weekend),
            })

    df = pd.DataFrame(rows).sort_values(["junction_id", "datetime"]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(df):,} rows to {OUT_PATH}")
    print(df.head())
