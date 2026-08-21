"""
ev_module.py
-------------
Core Component 4: EV-specific Enhancements.
  - Predict energy use for EVs as a function of route and traffic.
  - Suggest charging stations dynamically to reduce detours/delays.
  - Simulate departure-time/route scenarios and pick the most efficient.

Charging-station data below is a small illustrative directory. Swap in a
real provider (e.g. Open Charge Map API, which is free and keyless) by
replacing `CHARGING_STATIONS` with a live API call in production.
"""
from dataclasses import dataclass
from typing import List, Dict
import pandas as pd

# Illustrative charging network. In production, replace with a live call to
# the Open Charge Map API (https://openchargemap.org/site/develop/api),
# which needs no billing account (unlike Google Maps).
CHARGING_STATIONS = [
    {"name": "Station A - City Center",    "detour_km": 1.2, "avg_wait_min": 8,  "charge_time_min": 25, "kw": 50},
    {"name": "Station B - Highway Plaza",  "detour_km": 0.4, "avg_wait_min": 3,  "charge_time_min": 20, "kw": 120},
    {"name": "Station C - Mall Parking",   "detour_km": 2.5, "avg_wait_min": 15, "charge_time_min": 35, "kw": 22},
    {"name": "Station D - Airport Rd",     "detour_km": 3.1, "avg_wait_min": 5,  "charge_time_min": 22, "kw": 100},
]

BASE_EFFICIENCY_KWH_PER_KM = 0.18  # typical mid-size EV, flat road, moderate speed


def estimate_energy_kwh(distance_km: float, congestion_ratio: float = 1.0,
                         efficiency_kwh_per_km: float = BASE_EFFICIENCY_KWH_PER_KM,
                         hvac_on: bool = False) -> float:
    """Simple physically-motivated energy model:
    - stop-and-go traffic (higher congestion_ratio) increases consumption
      due to repeated acceleration (captured via a congestion penalty curve)
    - HVAC adds a flat overhead
    """
    congestion_penalty = 1 + 0.35 * max(0.0, congestion_ratio - 1.0)
    hvac_overhead = 1.08 if hvac_on else 1.0
    return distance_km * efficiency_kwh_per_km * congestion_penalty * hvac_overhead


def suggest_charging_stations(current_range_km: float, remaining_trip_km: float,
                               stations: List[Dict] = CHARGING_STATIONS,
                               top_n: int = 3) -> List[Dict]:
    """Rank stations by a composite 'cost' = detour distance + wait + charge time,
    only recommending a stop if remaining range is insufficient."""
    if current_range_km >= remaining_trip_km * 1.1:  # 10% safety margin, no stop needed
        return []

    ranked = sorted(
        stations,
        key=lambda s: s["detour_km"] * 2 + s["avg_wait_min"] + s["charge_time_min"] * 0.5,
    )
    return ranked[:top_n]


@dataclass
class ScenarioResult:
    label: str
    departure_offset_min: int
    route: str
    travel_time_min: float
    energy_kwh: float
    needs_charging_stop: bool
    total_cost_score: float


def simulate_scenarios(distance_km: float, requested_departure: pd.Timestamp,
                        battery_pct: float, battery_capacity_kwh: float,
                        congestion_fn, route_options=("fastest", "shortest", "eco"),
                        offsets=(-30, 0, 30, 60)) -> List[ScenarioResult]:
    """Brute-force scenario simulation (complements the RL agent): evaluates
    every (route, departure-offset) combination and scores it, so results
    can be shown side-by-side on the dashboard."""
    route_distance_factor = {"fastest": 1.00, "shortest": 0.92, "eco": 1.08}
    route_congestion_sensitivity = {"fastest": 1.0, "shortest": 1.15, "eco": 0.85}

    results = []
    for route in route_options:
        for offset in offsets:
            dep_time = requested_departure + pd.Timedelta(minutes=offset)
            congestion = congestion_fn(dep_time)
            congestion = 1 + (congestion - 1) * route_congestion_sensitivity[route]

            dist = distance_km * route_distance_factor[route]
            travel_time_min = (dist / 45) * 60 * congestion
            energy_kwh = estimate_energy_kwh(dist, congestion)
            energy_pct = 100 * energy_kwh / battery_capacity_kwh
            remaining_pct = battery_pct - energy_pct
            needs_stop = remaining_pct < 15

            cost = travel_time_min + abs(offset) * 0.15 + (60 if needs_stop else 0)
            results.append(ScenarioResult(
                label=f"{route} @ {offset:+d}min",
                departure_offset_min=offset, route=route,
                travel_time_min=round(travel_time_min, 1),
                energy_kwh=round(energy_kwh, 2),
                needs_charging_stop=needs_stop,
                total_cost_score=round(cost, 1),
            ))
    return sorted(results, key=lambda r: r.total_cost_score)


if __name__ == "__main__":
    from data_acquisition import estimate_congestion_ratio_from_time

    scenarios = simulate_scenarios(
        distance_km=30, requested_departure=pd.Timestamp("2026-08-17 08:00"),
        battery_pct=35, battery_capacity_kwh=60,
        congestion_fn=estimate_congestion_ratio_from_time,
    )
    print("Top 3 scenarios:")
    for s in scenarios[:3]:
        print(s)

    stations = suggest_charging_stations(current_range_km=40, remaining_trip_km=90)
    print("\nSuggested charging stations:")
    for s in stations:
        print(s)
