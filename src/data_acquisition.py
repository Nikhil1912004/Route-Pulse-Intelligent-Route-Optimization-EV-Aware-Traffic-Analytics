"""
data_acquisition.py
--------------------
Core Component 1: Data Acquisition (real-time + historical).

Real-time traffic:
    - Primary: Google Maps Distance Matrix API (traffic-aware ETAs), used
      because the proposal explicitly names Google Maps for route plotting.
    - Fallback: OpenStreetMap-based OSRM routing (free, no key) when no
      GOOGLE_MAPS_API_KEY is set, so the pipeline still runs without billing.

Historical traffic:
    - Loads data/historical_traffic.csv (Kaggle-style; see
      data/generate_historical_data.py for how to swap in a real Kaggle file).

Set your key as an environment variable before running with live data:
    export GOOGLE_MAPS_API_KEY="your_key_here"
"""
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
HIST_CSV = Path(os.environ.get("HISTORICAL_TRAFFIC_CSV", str(DATA_DIR / "historical_traffic.csv")))

OSRM_BASE_URL = "https://router.project-osrm.org"  # free public demo server


@dataclass
class TrafficSnapshot:
    origin: str
    destination: str
    distance_km: float
    duration_min: float               # normal (no traffic) duration
    duration_in_traffic_min: float     # traffic-aware duration
    congestion_ratio: float            # duration_in_traffic / duration
    source: str                        # "google_maps" | "osrm" | "simulated"


class TrafficDataClient:
    """Unified client: uses Google Maps if a key is available, else OSRM,
    else a deterministic simulated fallback (so the app never hard-fails)."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("GOOGLE_MAPS_API_KEY")
        self._gmaps = None
        if self.api_key:
            try:
                import googlemaps
                self._gmaps = googlemaps.Client(key=self.api_key)
            except Exception as e:  # pragma: no cover
                print(f"[data_acquisition] Google Maps client init failed: {e}")
                self._gmaps = None

    # ------------------------------------------------------------------
    def get_realtime_traffic(self, origin: str, destination: str) -> TrafficSnapshot:
        if self._gmaps:
            return self._from_google_maps(origin, destination)
        try:
            return self._from_osrm(origin, destination)
        except Exception as e:
            print(f"[data_acquisition] OSRM unavailable ({e}); using simulated fallback.")
            return self._simulated(origin, destination)

    # ------------------------------------------------------------------
    def _from_google_maps(self, origin, destination) -> TrafficSnapshot:
        result = self._gmaps.distance_matrix(
            origins=[origin], destinations=[destination],
            mode="driving", departure_time="now", traffic_model="best_guess",
        )
        el = result["rows"][0]["elements"][0]
        dist_km = el["distance"]["value"] / 1000
        dur_min = el["duration"]["value"] / 60
        dur_traffic_min = el.get("duration_in_traffic", el["duration"])["value"] / 60
        return TrafficSnapshot(
            origin, destination, dist_km, dur_min, dur_traffic_min,
            congestion_ratio=dur_traffic_min / max(dur_min, 1e-6),
            source="google_maps",
        )

    # ------------------------------------------------------------------
    def _geocode_osm(self, place: str):
        r = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": place, "format": "json", "limit": 1},
            headers={"User-Agent": "traffic-ev-analytics/1.0"}, timeout=10,
        )
        r.raise_for_status()
        j = r.json()
        if not j:
            raise ValueError(f"Could not geocode '{place}'")
        return float(j[0]["lon"]), float(j[0]["lat"])

    def _from_osrm(self, origin, destination) -> TrafficSnapshot:
        o_lon, o_lat = self._geocode_osm(origin)
        d_lon, d_lat = self._geocode_osm(destination)
        url = f"{OSRM_BASE_URL}/route/v1/driving/{o_lon},{o_lat};{d_lon},{d_lat}"
        r = requests.get(url, params={"overview": "false"}, timeout=10)
        r.raise_for_status()
        route = r.json()["routes"][0]
        dist_km = route["distance"] / 1000
        dur_min = route["duration"] / 60
        # OSRM demo server has no live-traffic layer -> approximate current
        # congestion from time-of-day using the historical model.
        congestion_ratio = estimate_congestion_ratio_from_time(pd.Timestamp.now())
        return TrafficSnapshot(
            origin, destination, dist_km, dur_min, dur_min * congestion_ratio,
            congestion_ratio=congestion_ratio, source="osrm",
        )

    def _simulated(self, origin, destination) -> TrafficSnapshot:
        dist_km = 12.0
        dur_min = 18.0
        ratio = estimate_congestion_ratio_from_time(pd.Timestamp.now())
        return TrafficSnapshot(origin, destination, dist_km, dur_min,
                                dur_min * ratio, ratio, source="simulated")


def estimate_congestion_ratio_from_time(ts: pd.Timestamp) -> float:
    """Cheap heuristic congestion multiplier (1.0 = free flow) used when no
    live traffic layer is available; mirrors the rush-hour shape used in the
    synthetic historical data so downstream logic stays consistent."""
    hour = ts.hour + ts.minute / 60
    morning = 0.9 * pow(2.71828, -((hour - 8) ** 2) / (2 * 1.5 ** 2))
    evening = 0.9 * pow(2.71828, -((hour - 17.5) ** 2) / (2 * 2 ** 2))
    weekend_discount = 0.4 if ts.dayofweek >= 5 else 1.0
    return 1.0 + weekend_discount * (morning + evening)


def load_historical_data(path: Path = HIST_CSV) -> pd.DataFrame:
    """Loads the Kaggle-style historical traffic CSV (real or synthetic)."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python data/generate_historical_data.py` "
            f"first, or place a Kaggle traffic CSV at this path."
        )
    df = pd.read_csv(path, parse_dates=["datetime"])
    required = {"junction_id", "datetime", "vehicle_count", "temp_c", "rain_mm", "weather_main", "is_holiday", "is_weekend"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Historical traffic data is missing required columns: {sorted(missing)}")
    return df


if __name__ == "__main__":
    client = TrafficDataClient()
    snap = client.get_realtime_traffic("Islamabad, Pakistan", "Rawalpindi, Pakistan")
    print(snap)
