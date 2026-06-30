from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .evaluation import compare_schedules
from .features import add_flexibility_features, attach_predictions
from .optimizer import OptimizerWeights, simulate_online_mpc
from .scheduler import SchedulerConfig, make_uncontrolled_schedule


@dataclass
class ControllerCalibration:
    energy_margin_kwh: float
    departure_margin_min: float
    energy_scale: float
    departure_scale: float
    deadline_weight: float
    target_service_pct: float
    selected_by: str


def apply_safety_margins(
    sessions: pd.DataFrame,
    predictions: pd.DataFrame,
    energy_margin_kwh: float,
    departure_margin_min: float,
) -> pd.DataFrame:
    """Attach predictions and apply controller safety margins."""
    scheduled = attach_predictions(sessions, predictions)
    scheduled["raw_predicted_energy_kwh"] = scheduled["predicted_energy_kwh"]
    scheduled["raw_predicted_departure_time"] = scheduled["predicted_departure_time"]
    scheduled["predicted_energy_kwh"] = scheduled["predicted_energy_kwh"] + energy_margin_kwh
    scheduled["predicted_departure_time"] = (
        scheduled["predicted_departure_time"] + pd.to_timedelta(departure_margin_min, unit="min")
    )
    return add_flexibility_features(
        scheduled,
        energy_column="predicted_energy_kwh",
        departure_column="predicted_departure_time",
        prefix="predicted_",
    )


def calibrate_controller_margins(
    validation_sessions: pd.DataFrame,
    validation_predictions: pd.DataFrame,
    carbon_price: pd.DataFrame,
    config: SchedulerConfig,
    base_energy_margin_kwh: float,
    base_departure_margin_min: float,
    target_service_pct: float = 95.0,
    energy_scales: tuple[float, ...] = (1.0, 3.0, 5.0),
    departure_scales: tuple[float, ...] = (0.0, 1.0),
    deadline_weights: tuple[float, ...] = (10.0, 25.0),
    service_guard: bool = False,
    service_guard_slack_slots: int = 4,
) -> tuple[ControllerCalibration, pd.DataFrame]:
    """Select controller safety margins using validation-period service quality.

    The sweep never sees the test period. It prioritizes candidates that meet the
    service target, then chooses the best carbon/cost/peak trade-off among them.
    If no candidate reaches the target, it picks the highest-service candidate.
    """
    rows = []
    uncontrolled_cache: pd.DataFrame | None = None
    for energy_scale in energy_scales:
        for departure_scale in departure_scales:
            for deadline_weight in deadline_weights:
                energy_margin = base_energy_margin_kwh * energy_scale
                departure_margin = base_departure_margin_min * departure_scale
                scheduled = apply_safety_margins(
                    validation_sessions,
                    validation_predictions,
                    energy_margin,
                    departure_margin,
                )
                if uncontrolled_cache is None:
                    uncontrolled_cache = make_uncontrolled_schedule(scheduled, carbon_price)
                mpc = simulate_online_mpc(
                    scheduled,
                    carbon_price,
                    config,
                    weights=OptimizerWeights(deadline=deadline_weight),
                    service_guard=service_guard,
                    service_guard_slack_slots=service_guard_slack_slots,
                    strategy_name="ml_mpc",
                )
                comparison = compare_schedules(
                    {"uncontrolled": uncontrolled_cache, "ml_mpc": mpc},
                    sessions=scheduled,
                )
                row = comparison.loc["ml_mpc"].to_dict()
                row.update(
                    {
                        "energy_scale": energy_scale,
                        "departure_scale": departure_scale,
                        "deadline_weight": deadline_weight,
                        "energy_margin_kwh": energy_margin,
                        "departure_margin_min": departure_margin,
                    }
                )
                rows.append(row)

    results = pd.DataFrame(rows)
    results["service_gap_pct"] = target_service_pct - results["sessions_fully_served_pct"]
    results["meets_service_target"] = results["sessions_fully_served_pct"] >= target_service_pct
    results["tradeoff_score"] = (
        results["carbon_reduction_pct"].fillna(0)
        + results["cost_reduction_pct"].fillna(0)
        + 0.2 * results["peak_reduction_pct"].fillna(0)
        - 5.0 * results["mean_unmet_kwh"].fillna(0)
    )

    feasible = results[results["meets_service_target"]].copy()
    if not feasible.empty:
        best = feasible.sort_values(
            ["tradeoff_score", "sessions_fully_served_pct"],
            ascending=[False, False],
        ).iloc[0]
        selected_by = "service_target_then_tradeoff_score"
    else:
        best = results.sort_values(
            ["sessions_fully_served_pct", "tradeoff_score"],
            ascending=[False, False],
        ).iloc[0]
        selected_by = "highest_service_available"

    calibration = ControllerCalibration(
        energy_margin_kwh=float(best["energy_margin_kwh"]),
        departure_margin_min=float(best["departure_margin_min"]),
        energy_scale=float(best["energy_scale"]),
        departure_scale=float(best["departure_scale"]),
        deadline_weight=float(best["deadline_weight"]),
        target_service_pct=target_service_pct,
        selected_by=selected_by,
    )
    return calibration, results.sort_values(
        ["meets_service_target", "tradeoff_score", "sessions_fully_served_pct"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
