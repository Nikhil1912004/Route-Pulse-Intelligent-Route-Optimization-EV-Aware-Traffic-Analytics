"""
route_planner.py
------------------
Core Component 3: Integrate with Route Planning.
  - Plot routes using the Google Maps API (via googlemaps python client).
  - Integrate traffic forecast (forecasting.py) + EV logic (ev_module.py) to
    recommend: optimal departure time, best traffic-free route, and
    optimized charging stops.

If GOOGLE_MAPS_API_KEY is not set, `plot_route()` returns a clearly-labeled
simulated polyline/summary instead of failing, so the rest of the pipeline
(forecast -> RL -> EV -> dashboard) still runs end-to-end.
"""
import os
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict
import pandas as pd

from data_acquisition import TrafficDataClient, estimate_congestion_ratio_from_time
from ev_module import estimate_energy_kwh, suggest_charging_stations, simulate_scenarios
from rl_agent import TripContext, EVProfile, recommend_best_departure_and_route


@dataclass
class RoutePlan:
    origin: str
    destination: str
    distance_km: float
    recommended_departure: pd.Timestamp
    recommended_route: str
    estimated_travel_time_min: float
    estimated_energy_kwh: float
    charging_stops: List[Dict]
    top_alternatives: List[dict]
    data_source: str


def plot_route_on_google_maps(origin: str, destination: str, api_key: Optional[str] = None):
    """Thin wrapper around googlemaps.Client().directions(). Requires
    GOOGLE_MAPS_API_KEY (env var or arg) + billing enabled on the Google
    Cloud project. Returns polyline + leg summary for plotting on a map
    widget (e.g. in the Streamlit dashboard via st.map or folium)."""
    key = api_key or os.environ.get("GOOGLE_MAPS_API_KEY")
    if not key:
        return {
            "status": "SIMULATED_NO_API_KEY",
            "note": "Set GOOGLE_MAPS_API_KEY to plot a real route via Google Maps.",
            "origin": origin, "destination": destination,
        }
    import googlemaps
    gmaps = googlemaps.Client(key=key)
    directions = gmaps.directions(origin, destination, mode="driving",
                                   departure_time="now")
    if not directions:
        raise RuntimeError("No route found by Google Maps Directions API.")
    leg = directions[0]["legs"][0]
    return {
        "status": "OK",
        "polyline": directions[0]["overview_polyline"]["points"],
        "distance_km": leg["distance"]["value"] / 1000,
        "duration_min": leg["duration"]["value"] / 60,
        "steps": [s["html_instructions"] for s in leg["steps"]],
    }


def plan_trip(origin: str, destination: str, requested_departure: pd.Timestamp,
              ev: EVProfile, distance_km_override: Optional[float] = None) -> RoutePlan:
    """End-to-end: real-time snapshot -> RL best departure/route ->
    scenario table -> energy estimate -> charging stop suggestions."""
    client = TrafficDataClient()
    snap = client.get_realtime_traffic(origin, destination)
    distance_km = distance_km_override or snap.distance_km

    ctx = TripContext(distance_km=distance_km,
                       requested_departure=requested_departure, ev=ev)
    best, top5 = recommend_best_departure_and_route(ctx, episodes=600)

    scenarios = simulate_scenarios(
        distance_km=distance_km, requested_departure=requested_departure,
        battery_pct=ev.battery_pct, battery_capacity_kwh=ev.battery_capacity_kwh,
        congestion_fn=estimate_congestion_ratio_from_time,
    )
    top_scenario = scenarios[0]

    congestion = estimate_congestion_ratio_from_time(best["departure_time"])
    energy_kwh = estimate_energy_kwh(distance_km, congestion)
    current_range_km = (ev.battery_pct / 100) * ev.battery_capacity_kwh / ev.efficiency_kwh_per_km
    stops = suggest_charging_stations(current_range_km, distance_km)

    plan = RoutePlan(
        origin=origin, destination=destination, distance_km=round(distance_km, 1),
        recommended_departure=best["departure_time"],
        recommended_route=best["route"],
        estimated_travel_time_min=top_scenario.travel_time_min,
        estimated_energy_kwh=round(energy_kwh, 2),
        charging_stops=stops,
        top_alternatives=top5,
        data_source=snap.source,
    )
    return plan


if __name__ == "__main__":
    ev = EVProfile(battery_capacity_kwh=60, battery_pct=35)
    plan = plan_trip(
        origin="Islamabad, Pakistan", destination="Rawalpindi, Pakistan",
        requested_departure=pd.Timestamp("2026-08-17 08:00"), ev=ev,
        distance_km_override=22,
    )
    print(plan)
