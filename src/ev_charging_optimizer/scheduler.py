from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SchedulerConfig:
    interval_minutes: int = 15
    site_capacity_kw: float = 95.0
    carbon_weight: float = 0.55
    price_weight: float = 0.25
    peak_weight: float = 0.20


def _slot_energy(max_power_kw: float, interval_minutes: int) -> float:
    return max_power_kw * interval_minutes / 60


def _normalise(values: pd.Series) -> pd.Series:
    spread = values.max() - values.min()
    if spread == 0:
        return values * 0
    return (values - values.min()) / spread


def schedule_sessions(
    sessions: pd.DataFrame,
    carbon_price: pd.DataFrame,
    config: SchedulerConfig | None = None,
) -> pd.DataFrame:
    """Greedy carbon-aware schedule with per-charger and site capacity constraints."""
    config = config or SchedulerConfig()
    profile = carbon_price.copy().sort_values("timestamp").reset_index(drop=True)
    profile["slot"] = profile["timestamp"]
    profile["scheduled_kwh"] = 0.0
    profile["scheduled_kw"] = 0.0
    profile["carbon_score"] = _normalise(profile["carbon_g_per_kwh"])
    profile["price_score"] = _normalise(profile["price_per_kwh"])

    rows = []
    sessions = sessions.sort_values("arrival_time").reset_index(drop=True)
    for session_id, session in sessions.iterrows():
        energy_needed = float(session.get("predicted_energy_kwh", session["energy_kwh"]))
        max_power_kw = float(session.get("max_power_kw", 6.6))
        per_slot_kwh = _slot_energy(max_power_kw, config.interval_minutes)
        deadline = session.get("predicted_departure_time", session["departure_time"])
        mask = (profile["slot"] >= session["arrival_time"]) & (profile["slot"] < deadline)
        candidates = profile.loc[mask].copy()
        if candidates.empty:
            rows.append(_session_summary(session_id, session, energy_needed, 0.0))
            continue

        while energy_needed > 1e-6:
            capacity_kwh = (
                config.site_capacity_kw - profile.loc[candidates.index, "scheduled_kw"]
            ).clip(lower=0) * config.interval_minutes / 60
            available = np.minimum(per_slot_kwh, capacity_kwh)
            feasible = candidates.index[available > 1e-6]
            if len(feasible) == 0:
                break
            dynamic_peak_score = _normalise(profile.loc[feasible, "scheduled_kw"])
            score = (
                config.carbon_weight * profile.loc[feasible, "carbon_score"]
                + config.price_weight * profile.loc[feasible, "price_score"]
                + config.peak_weight * dynamic_peak_score
            )
            best_idx = score.idxmin()
            deliver = min(energy_needed, float(available.loc[best_idx]))
            profile.loc[best_idx, "scheduled_kwh"] += deliver
            profile.loc[best_idx, "scheduled_kw"] += deliver / (config.interval_minutes / 60)
            rows.append(
                {
                    "session_id": session_id,
                    "station_id": session["station_id"],
                    "timestamp": profile.loc[best_idx, "slot"],
                    "energy_kwh": deliver,
                    "power_kw": deliver / (config.interval_minutes / 60),
                    "carbon_g_per_kwh": profile.loc[best_idx, "carbon_g_per_kwh"],
                    "price_per_kwh": profile.loc[best_idx, "price_per_kwh"],
                    "strategy": "smart",
                }
            )
            energy_needed -= deliver

    schedule = pd.DataFrame(rows)
    if schedule.empty:
        return pd.DataFrame(columns=["session_id", "timestamp", "energy_kwh", "power_kw", "strategy"])
    return schedule.sort_values(["timestamp", "session_id"]).reset_index(drop=True)


def make_uncontrolled_schedule(
    sessions: pd.DataFrame,
    carbon_price: pd.DataFrame,
    interval_minutes: int = 15,
) -> pd.DataFrame:
    """Immediate charging baseline that starts at arrival and charges at max power."""
    profile = carbon_price.set_index("timestamp").sort_index()
    rows = []
    for session_id, session in sessions.sort_values("arrival_time").reset_index(drop=True).iterrows():
        remaining = float(session["energy_kwh"])
        slot = pd.Timestamp(session["arrival_time"]).floor(f"{interval_minutes}min")
        deadline = pd.Timestamp(session["departure_time"])
        per_slot_kwh = _slot_energy(float(session.get("max_power_kw", 6.6)), interval_minutes)
        while remaining > 1e-6 and slot < deadline:
            if slot in profile.index:
                deliver = min(remaining, per_slot_kwh)
                rows.append(
                    {
                        "session_id": session_id,
                        "station_id": session["station_id"],
                        "timestamp": slot,
                        "energy_kwh": deliver,
                        "power_kw": deliver / (interval_minutes / 60),
                        "carbon_g_per_kwh": profile.loc[slot, "carbon_g_per_kwh"],
                        "price_per_kwh": profile.loc[slot, "price_per_kwh"],
                        "strategy": "uncontrolled",
                    }
                )
                remaining -= deliver
            slot += pd.Timedelta(minutes=interval_minutes)
    return pd.DataFrame(rows).sort_values(["timestamp", "session_id"]).reset_index(drop=True)


def _session_summary(session_id: int, session: pd.Series, requested: float, delivered: float) -> dict:
    return {
        "session_id": session_id,
        "station_id": session["station_id"],
        "timestamp": session["arrival_time"],
        "energy_kwh": delivered,
        "power_kw": 0.0,
        "carbon_g_per_kwh": np.nan,
        "price_per_kwh": np.nan,
        "strategy": "smart",
        "requested_kwh": requested,
    }
