"""
rl_agent.py
------------
Core Component 2 (cont.): Reinforcement learning to suggest the best
departure time / route for EVs, subject to EV-specific constraints
(range, charging needs) and predicted congestion.

Approach: tabular Q-learning over a small, interpretable state/action space.
  STATE  = (departure_hour_bucket, battery_level_bucket)
  ACTION = (route_choice, departure_offset)
  REWARD = -(travel_time + energy_penalty + charging_delay_penalty
             + range_anxiety_penalty)

This is intentionally lightweight (no GPU / huge replay buffers needed) so it
trains in seconds and is easy to explain in a report, while still satisfying
the "RL selects best departure time or route" requirement. It plugs directly
into the forecasting module's congestion predictions and the EV energy model.
"""
from dataclasses import dataclass, field
from itertools import product
import numpy as np

from ev_module import estimate_energy_kwh, CHARGING_STATIONS
from data_acquisition import estimate_congestion_ratio_from_time
import pandas as pd

DEPARTURE_OFFSETS = [-60, -30, 0, 30, 60, 90, 120]   # minutes relative to requested time
ROUTES = ["fastest", "shortest", "eco"]               # candidate routes, each with a distance/detour factor
ROUTE_DISTANCE_FACTOR = {"fastest": 1.00, "shortest": 0.92, "eco": 1.08}
ROUTE_CONGESTION_SENSITIVITY = {"fastest": 1.0, "shortest": 1.15, "eco": 0.85}

BATTERY_BUCKETS = [10, 30, 50, 70, 90]  # % remaining, bucketed


@dataclass
class EVProfile:
    battery_capacity_kwh: float = 60.0
    battery_pct: float = 50.0
    efficiency_kwh_per_km: float = 0.18
    min_reserve_pct: float = 15.0


@dataclass
class TripContext:
    distance_km: float
    requested_departure: pd.Timestamp
    ev: EVProfile = field(default_factory=EVProfile)


def _battery_bucket(pct):
    return min(BATTERY_BUCKETS, key=lambda b: abs(b - pct))


def _hour_bucket(ts: pd.Timestamp, offset_min: int):
    return (ts + pd.Timedelta(minutes=offset_min)).hour


class QLearningRouteAgent:
    def __init__(self, alpha=0.2, gamma=0.9, epsilon=0.2, seed=0):
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.rng = np.random.default_rng(seed)
        self.actions = list(product(ROUTES, DEPARTURE_OFFSETS))
        self.Q = {}  # (state) -> np.array over actions

    def _q_row(self, state):
        if state not in self.Q:
            self.Q[state] = np.zeros(len(self.actions))
        return self.Q[state]

    def _reward(self, ctx: TripContext, route: str, offset_min: int) -> float:
        dep_time = ctx.requested_departure + pd.Timedelta(minutes=offset_min)
        congestion = estimate_congestion_ratio_from_time(dep_time)
        congestion = 1 + (congestion - 1) * ROUTE_CONGESTION_SENSITIVITY[route]

        dist = ctx.distance_km * ROUTE_DISTANCE_FACTOR[route]
        base_speed_kmh = 45
        travel_time_min = (dist / base_speed_kmh) * 60 * congestion

        energy_kwh = estimate_energy_kwh(dist, congestion)
        energy_pct = 100 * energy_kwh / ctx.ev.battery_capacity_kwh
        remaining_pct = ctx.ev.battery_pct - energy_pct

        # penalties
        time_penalty = travel_time_min
        wait_penalty = abs(offset_min) * 0.15          # discourage large deviations
        range_penalty = 0.0
        if remaining_pct < ctx.ev.min_reserve_pct:
            # not enough range -> must add a charging stop
            nearest = min(CHARGING_STATIONS,
                          key=lambda s: abs(s["detour_km"]))
            charging_delay = nearest["avg_wait_min"] + nearest["charge_time_min"]
            range_penalty = charging_delay + nearest["detour_km"] * 2
        if remaining_pct < 0:
            range_penalty += 500  # heavy penalty: would strand the vehicle

        reward = -(time_penalty + wait_penalty + range_penalty)
        return reward

    def train(self, ctx: TripContext, episodes=800):
        for ep in range(episodes):
            state = (_hour_bucket(ctx.requested_departure, 0),
                     _battery_bucket(ctx.ev.battery_pct))
            q_row = self._q_row(state)

            if self.rng.random() < self.epsilon:
                a_idx = self.rng.integers(len(self.actions))
            else:
                a_idx = int(np.argmax(q_row))
            route, offset = self.actions[a_idx]

            reward = self._reward(ctx, route, offset)
            next_state = (_hour_bucket(ctx.requested_departure, offset),
                          _battery_bucket(ctx.ev.battery_pct))
            next_row = self._q_row(next_state)

            td_target = reward + self.gamma * np.max(next_row)
            q_row[a_idx] += self.alpha * (td_target - q_row[a_idx])
        return self

    def recommend(self, ctx: TripContext):
        """Greedy best action after training, with full ranked table for transparency."""
        state = (_hour_bucket(ctx.requested_departure, 0),
                 _battery_bucket(ctx.ev.battery_pct))
        q_row = self._q_row(state)
        ranked_idx = np.argsort(-q_row)
        results = []
        for idx in ranked_idx:
            route, offset = self.actions[idx]
            results.append({
                "route": route,
                "departure_offset_min": offset,
                "departure_time": (ctx.requested_departure +
                                    pd.Timedelta(minutes=offset)),
                "q_value": float(q_row[idx]),
            })
        return results


def recommend_best_departure_and_route(ctx: TripContext, episodes=800):
    agent = QLearningRouteAgent().train(ctx, episodes=episodes)
    ranking = agent.recommend(ctx)
    return ranking[0], ranking[:5]


if __name__ == "__main__":
    ctx = TripContext(
        distance_km=25,
        requested_departure=pd.Timestamp("2026-08-17 08:00"),
        ev=EVProfile(battery_pct=40),
    )
    best, top5 = recommend_best_departure_and_route(ctx)
    print("Best recommendation:", best)
    print("\nTop 5 options:")
    for r in top5:
        print(r)
