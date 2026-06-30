from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".matplotlib-cache"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def schedule_metrics(
    schedule: pd.DataFrame,
    sessions: pd.DataFrame | None = None,
    interval_minutes: int = 15,
) -> dict[str, float]:
    if sessions is not None and not schedule.empty:
        schedule = _cap_schedule_to_actual_demand(schedule, sessions)
    if schedule.empty:
        return {
            "delivered_kwh": 0.0,
            "peak_kw": 0.0,
            "carbon_kg": 0.0,
            "avg_carbon_kg_per_kwh": 0.0,
            "energy_cost": 0.0,
            "avg_cost_per_kwh": 0.0,
            "load_factor": 0.0,
            "sessions_fully_served_pct": 0.0,
            "mean_unmet_kwh": 0.0,
            "deadline_violation_rate_pct": 0.0,
        }
    by_slot = schedule.groupby("timestamp", as_index=False)["power_kw"].sum()
    delivered_kwh = float(schedule["energy_kwh"].sum())
    carbon_kg = float((schedule["energy_kwh"] * schedule["carbon_g_per_kwh"] / 1000).sum())
    cost = float((schedule["energy_kwh"] * schedule["price_per_kwh"]).sum())
    peak_kw = float(by_slot["power_kw"].max())
    metrics = {
        "delivered_kwh": delivered_kwh,
        "peak_kw": peak_kw,
        "carbon_kg": carbon_kg,
        "avg_carbon_kg_per_kwh": carbon_kg / delivered_kwh if delivered_kwh else 0.0,
        "energy_cost": cost,
        "avg_cost_per_kwh": cost / delivered_kwh if delivered_kwh else 0.0,
        "load_factor": float(by_slot["power_kw"].mean() / peak_kw) if peak_kw else 0.0,
    }
    metrics.update(_service_metrics(schedule, sessions))
    return metrics


def compare_schedules(schedules: dict[str, pd.DataFrame], sessions: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    for name, schedule in schedules.items():
        metrics = schedule_metrics(schedule, sessions=sessions)
        metrics["strategy"] = name
        rows.append(metrics)
    result = pd.DataFrame(rows).set_index("strategy")
    if "uncontrolled" in result.index:
        for name in result.index:
            if name == "uncontrolled":
                continue
            result.loc[name, "peak_reduction_pct"] = _reduction(
                result.loc["uncontrolled", "peak_kw"], result.loc[name, "peak_kw"]
            )
            result.loc[name, "carbon_reduction_pct"] = _reduction(
                result.loc["uncontrolled", "carbon_kg"], result.loc[name, "carbon_kg"]
            )
            result.loc[name, "carbon_intensity_reduction_pct"] = _reduction(
                result.loc["uncontrolled", "avg_carbon_kg_per_kwh"], result.loc[name, "avg_carbon_kg_per_kwh"]
            )
            result.loc[name, "cost_reduction_pct"] = _reduction(
                result.loc["uncontrolled", "energy_cost"], result.loc[name, "energy_cost"]
            )
            result.loc[name, "unit_cost_reduction_pct"] = _reduction(
                result.loc["uncontrolled", "avg_cost_per_kwh"], result.loc[name, "avg_cost_per_kwh"]
            )
    return result


def plot_load_profiles(schedules: dict[str, pd.DataFrame], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 5))
    for name, schedule in schedules.items():
        load = schedule.groupby("timestamp")["power_kw"].sum().sort_index()
        ax.plot(load.index, load.values, label=name, linewidth=1.5)
    ax.set_title("Charging Load Profile")
    ax.set_ylabel("Power (kW)")
    ax.set_xlabel("Time")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_prediction_scatter(actual: pd.Series, predicted: pd.Series, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(actual, predicted, s=14, alpha=0.55)
    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())
    ax.plot([low, high], [low, high], color="black", linewidth=1)
    ax.set_title("Energy Prediction")
    ax.set_xlabel("Actual kWh")
    ax.set_ylabel("Predicted kWh")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _service_metrics(schedule: pd.DataFrame, sessions: pd.DataFrame | None) -> dict[str, float]:
    if sessions is None or len(sessions) == 0:
        return {
            "sessions_fully_served_pct": 0.0,
            "mean_unmet_kwh": 0.0,
            "deadline_violation_rate_pct": 0.0,
        }
    sessions = sessions.reset_index(drop=True)
    delivered = schedule.groupby("session_id")["energy_kwh"].sum()
    requested = sessions["energy_kwh"].astype(float)
    unmet = (requested - delivered.reindex(requested.index).fillna(0)).clip(lower=0)
    last_charge = schedule.groupby("session_id")["timestamp"].max()
    deadline = sessions["departure_time"]
    violated = []
    for idx in requested.index:
        incomplete = unmet.loc[idx] > 0.1
        late_last_action = last_charge.get(idx, pd.Timestamp.min) >= deadline.loc[idx]
        violated.append(bool(incomplete or late_last_action))
    return {
        "sessions_fully_served_pct": float((unmet <= 0.1).mean() * 100),
        "mean_unmet_kwh": float(unmet.mean()),
        "deadline_violation_rate_pct": float(np.mean(violated) * 100),
    }


def _cap_schedule_to_actual_demand(schedule: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    """Remove over-planned energy after each vehicle's actual demand is met."""
    sessions = sessions.reset_index(drop=True)
    actual_need = sessions["energy_kwh"].astype(float).to_dict()
    consumed = {idx: 0.0 for idx in actual_need}
    rows = []
    for row in schedule.sort_values(["session_id", "timestamp"]).to_dict("records"):
        session_id = int(row["session_id"])
        remaining = actual_need.get(session_id, 0.0) - consumed.get(session_id, 0.0)
        if remaining <= 1e-7:
            continue
        effective_energy = min(float(row["energy_kwh"]), remaining)
        row["energy_kwh"] = effective_energy
        row["power_kw"] = effective_energy * 60 / 15
        consumed[session_id] = consumed.get(session_id, 0.0) + effective_energy
        rows.append(row)
    if not rows:
        return schedule.iloc[0:0].copy()
    return pd.DataFrame(rows)


def _reduction(before: float, after: float) -> float:
    if before == 0:
        return 0.0
    return float((before - after) / before * 100)
