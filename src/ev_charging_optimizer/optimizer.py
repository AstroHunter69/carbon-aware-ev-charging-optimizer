from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

from .scheduler import SchedulerConfig, _slot_energy


@dataclass
class OptimizerWeights:
    carbon: float = 0.55
    price: float = 0.25
    deadline: float = 0.35
    peak: float = 4.0
    unmet: float = 1000.0


def optimize_charging_lp(
    sessions: pd.DataFrame,
    carbon_price: pd.DataFrame,
    config: SchedulerConfig | None = None,
    weights: OptimizerWeights | None = None,
    use_predictions: bool = True,
    strategy_name: str = "ml_mpc",
) -> pd.DataFrame:
    """Linear-programming MPC-style charging optimiser.

    Decision variables are per-session/per-slot energy, per-session unmet energy,
    and one peak-load variable. The controller minimises carbon, price, peak
    demand, and unmet-energy penalties under station and site constraints.
    """
    config = config or SchedulerConfig()
    weights = weights or OptimizerWeights()
    sessions = sessions.sort_values("arrival_time").reset_index(drop=True)
    profile = carbon_price.sort_values("timestamp").reset_index(drop=True).copy()
    slots = profile["timestamp"].tolist()
    if sessions.empty or profile.empty:
        return _empty_schedule(strategy_name)

    pair_to_var: dict[tuple[int, int], int] = {}
    var_costs: list[float] = []
    var_bounds: list[tuple[float, float]] = []
    dt_hours = config.interval_minutes / 60
    carbon_scale = max(float(profile["carbon_g_per_kwh"].max()), 1.0)
    price_scale = max(float(profile["price_per_kwh"].max()), 1.0)

    for i, session in sessions.iterrows():
        deadline = _deadline(session, use_predictions)
        energy = _energy(session, use_predictions)
        for t, slot in enumerate(slots):
            if session["arrival_time"] <= slot < deadline:
                idx = len(var_costs)
                pair_to_var[(i, t)] = idx
                carbon_cost = profile.loc[t, "carbon_g_per_kwh"] / carbon_scale
                price_cost = profile.loc[t, "price_per_kwh"] / price_scale
                dwell_seconds = max((deadline - pd.Timestamp(session["arrival_time"])).total_seconds(), 1.0)
                elapsed_seconds = max((pd.Timestamp(slot) - pd.Timestamp(session["arrival_time"])).total_seconds(), 0.0)
                deadline_cost = min(elapsed_seconds / dwell_seconds, 1.0)
                var_costs.append(
                    weights.carbon * carbon_cost
                    + weights.price * price_cost
                    + weights.deadline * deadline_cost
                )
                var_bounds.append((0, min(_slot_energy(session["max_power_kw"], config.interval_minutes), energy)))

    if not pair_to_var:
        return _empty_schedule(strategy_name)

    unmet_start = len(var_costs)
    for _ in range(len(sessions)):
        var_costs.append(weights.unmet)
        var_bounds.append((0, None))

    peak_var = len(var_costs)
    var_costs.append(weights.peak)
    var_bounds.append((0, config.site_capacity_kw))

    n_vars = len(var_costs)
    a_eq = lil_matrix((len(sessions), n_vars))
    b_eq = np.zeros(len(sessions))
    for i, session in sessions.iterrows():
        for (session_idx, _slot_idx), var_idx in pair_to_var.items():
            if session_idx == i:
                a_eq[i, var_idx] = 1
        a_eq[i, unmet_start + i] = 1
        b_eq[i] = _energy(session, use_predictions)

    slot_to_vars: dict[int, list[int]] = {}
    for (_session_idx, slot_idx), var_idx in pair_to_var.items():
        slot_to_vars.setdefault(slot_idx, []).append(var_idx)
    a_ub = lil_matrix((2 * len(slot_to_vars), n_vars))
    b_ub = np.zeros(2 * len(slot_to_vars))
    row_idx = 0
    for t, _slot in enumerate(slots):
        vars_for_slot = slot_to_vars.get(t)
        if not vars_for_slot:
            continue
        for var_idx in vars_for_slot:
            a_ub[row_idx, var_idx] = 1 / dt_hours
        b_ub[row_idx] = config.site_capacity_kw
        row_idx += 1
        for var_idx in vars_for_slot:
            a_ub[row_idx, var_idx] = 1 / dt_hours
        a_ub[row_idx, peak_var] = -1
        b_ub[row_idx] = 0
        row_idx += 1

    result = linprog(
        c=np.array(var_costs),
        A_ub=a_ub.tocsr(),
        b_ub=b_ub,
        A_eq=a_eq.tocsr(),
        b_eq=b_eq,
        bounds=var_bounds,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Charging optimisation failed: {result.message}")

    rows = []
    x = result.x
    for (session_idx, slot_idx), var_idx in pair_to_var.items():
        energy_kwh = float(x[var_idx])
        if energy_kwh <= 1e-7:
            continue
        session = sessions.loc[session_idx]
        output_session_id = int(session.get("original_session_id", session_idx))
        rows.append(
            {
                "session_id": output_session_id,
                "station_id": session["station_id"],
                "timestamp": profile.loc[slot_idx, "timestamp"],
                "energy_kwh": energy_kwh,
                "power_kw": energy_kwh / dt_hours,
                "carbon_g_per_kwh": profile.loc[slot_idx, "carbon_g_per_kwh"],
                "price_per_kwh": profile.loc[slot_idx, "price_per_kwh"],
                "strategy": strategy_name,
            }
        )
    if not rows:
        return _empty_schedule(strategy_name)
    return pd.DataFrame(rows).sort_values(["timestamp", "session_id"]).reset_index(drop=True)


def simulate_online_mpc(
    sessions: pd.DataFrame,
    carbon_price: pd.DataFrame,
    config: SchedulerConfig | None = None,
    weights: OptimizerWeights | None = None,
    horizon_hours: float = 24.0,
    service_guard: bool = False,
    service_guard_slack_slots: int = 4,
    strategy_name: str = "ml_mpc",
) -> pd.DataFrame:
    """Receding-horizon ML-MPC simulation without future-arrival leakage.

    At each time slot, only vehicles already connected are visible to the
    optimiser. The optimiser can plan over a future forecast horizon, but only
    the first slot's charging action is applied before the problem is rebuilt.
    Actual departures are used only by the simulator to decide whether a vehicle
    is still physically present.
    """
    config = config or SchedulerConfig()
    weights = weights or OptimizerWeights()
    sessions = sessions.sort_values("arrival_time").reset_index(drop=True).copy()
    sessions["original_session_id"] = sessions.index
    profile = carbon_price.sort_values("timestamp").reset_index(drop=True).copy()
    if sessions.empty or profile.empty:
        return _empty_schedule(strategy_name)

    remaining_plan = sessions["predicted_energy_kwh"].astype(float).to_numpy()
    remaining_actual = sessions["energy_kwh"].astype(float).to_numpy()
    rows = []
    dt = pd.Timedelta(minutes=config.interval_minutes)
    horizon = pd.Timedelta(hours=horizon_hours)

    for _, slot_row in profile.iterrows():
        slot = pd.Timestamp(slot_row["timestamp"])
        active_idx = np.where(
            (sessions["arrival_time"] <= slot)
            & (sessions["departure_time"] > slot)
            & (remaining_plan > 1e-7)
            & (remaining_actual > 1e-7)
        )[0]
        if len(active_idx) == 0:
            continue

        active = sessions.loc[active_idx].copy()
        active["predicted_energy_kwh"] = remaining_plan[active_idx]
        active["arrival_time"] = slot
        active["predicted_departure_time"] = pd.to_datetime(active["predicted_departure_time"])
        active.loc[active["predicted_departure_time"] <= slot, "predicted_departure_time"] = slot + dt
        site_capacity_for_mpc = config.site_capacity_kw

        if service_guard:
            guard_rows, remaining_kw = _service_guard_actions(
                active,
                slot_row,
                slot,
                remaining_plan,
                remaining_actual,
                config,
                service_guard_slack_slots,
            )
            rows.extend(guard_rows)
            site_capacity_for_mpc = remaining_kw
            if site_capacity_for_mpc <= 1e-7:
                continue
            active = active.loc[
                (remaining_plan[active.index.to_numpy()] > 1e-7)
                & (remaining_actual[active.index.to_numpy()] > 1e-7)
            ].copy()
            active["predicted_energy_kwh"] = remaining_plan[active.index.to_numpy()]
            if active.empty:
                continue

        horizon_profile = profile[
            (profile["timestamp"] >= slot)
            & (profile["timestamp"] < slot + horizon)
        ].copy()
        horizon_config = SchedulerConfig(
            interval_minutes=config.interval_minutes,
            site_capacity_kw=site_capacity_for_mpc,
            carbon_weight=config.carbon_weight,
            price_weight=config.price_weight,
            peak_weight=config.peak_weight,
        )
        planned = optimize_charging_lp(
            active,
            horizon_profile,
            config=horizon_config,
            weights=weights,
            use_predictions=True,
            strategy_name=strategy_name,
        )
        if planned.empty:
            continue

        first_actions = planned.loc[planned["timestamp"] == slot].copy()
        for action in first_actions.to_dict("records"):
            session_id = int(action["session_id"])
            deliver = min(
                float(action["energy_kwh"]),
                float(remaining_plan[session_id]),
                float(remaining_actual[session_id]),
            )
            if deliver <= 1e-7:
                continue
            remaining_plan[session_id] -= deliver
            remaining_actual[session_id] -= deliver
            action["energy_kwh"] = deliver
            action["power_kw"] = deliver / (config.interval_minutes / 60)
            rows.append(action)

    if not rows:
        return _empty_schedule(strategy_name)
    return pd.DataFrame(rows).sort_values(["timestamp", "session_id"]).reset_index(drop=True)


def _service_guard_actions(
    active: pd.DataFrame,
    slot_row: pd.Series,
    slot: pd.Timestamp,
    remaining_plan: np.ndarray,
    remaining_actual: np.ndarray,
    config: SchedulerConfig,
    slack_slots: int,
) -> tuple[list[dict], float]:
    """Reserve current-slot capacity for sessions close to infeasible."""
    dt_hours = config.interval_minutes / 60
    site_remaining_kwh = config.site_capacity_kw * dt_hours
    candidates = []
    for session_idx, session in active.iterrows():
        deadline = pd.Timestamp(session["predicted_departure_time"])
        slots_left = max(int(np.ceil((deadline - slot).total_seconds() / (config.interval_minutes * 60))), 1)
        per_slot = _slot_energy(float(session["max_power_kw"]), config.interval_minutes)
        required_per_slot = remaining_plan[session_idx] / slots_left
        is_urgent = slots_left <= slack_slots or required_per_slot >= 0.85 * per_slot
        if is_urgent:
            candidates.append((deadline, slots_left, session_idx, per_slot))

    rows = []
    for _deadline, _slots_left, session_idx, per_slot in sorted(candidates):
        if site_remaining_kwh <= 1e-7:
            break
        deliver = min(
            per_slot,
            float(remaining_plan[session_idx]),
            float(remaining_actual[session_idx]),
            site_remaining_kwh,
        )
        if deliver <= 1e-7:
            continue
        remaining_plan[session_idx] -= deliver
        remaining_actual[session_idx] -= deliver
        site_remaining_kwh -= deliver
        session = active.loc[session_idx]
        rows.append(
            {
                "session_id": int(session.get("original_session_id", session_idx)),
                "station_id": session["station_id"],
                "timestamp": slot,
                "energy_kwh": deliver,
                "power_kw": deliver / dt_hours,
                "carbon_g_per_kwh": slot_row["carbon_g_per_kwh"],
                "price_per_kwh": slot_row["price_per_kwh"],
                "strategy": "ml_mpc",
            }
        )
    return rows, site_remaining_kwh / dt_hours


def schedule_dispatch_policy(
    sessions: pd.DataFrame,
    carbon_price: pd.DataFrame,
    strategy: str,
    site_capacity_kw: float = 95.0,
    interval_minutes: int = 15,
) -> pd.DataFrame:
    """Simulate simple online baselines: FCFS, EDF, and equal-share."""
    sessions = sessions.sort_values("arrival_time").reset_index(drop=True).copy()
    profile = carbon_price.sort_values("timestamp").reset_index(drop=True)
    remaining = sessions["energy_kwh"].astype(float).to_numpy()
    rows = []
    dt_hours = interval_minutes / 60
    for _, slot_row in profile.iterrows():
        slot = slot_row["timestamp"]
        active = np.where((sessions["arrival_time"] <= slot) & (sessions["departure_time"] > slot) & (remaining > 1e-7))[0]
        if len(active) == 0:
            continue
        if strategy == "fcfs":
            order = active[np.argsort(sessions.loc[active, "arrival_time"].to_numpy())]
            allocations = _ordered_allocations(sessions, remaining, order, site_capacity_kw, interval_minutes)
        elif strategy == "edf":
            order = active[np.argsort(sessions.loc[active, "departure_time"].to_numpy())]
            allocations = _ordered_allocations(sessions, remaining, order, site_capacity_kw, interval_minutes)
        elif strategy == "equal_share":
            allocations = _equal_share_allocations(sessions, remaining, active, site_capacity_kw, interval_minutes)
        else:
            raise ValueError(f"Unknown dispatch strategy: {strategy}")
        for idx, energy_kwh in allocations.items():
            if energy_kwh <= 0:
                continue
            remaining[idx] -= energy_kwh
            rows.append(
                {
                    "session_id": int(idx),
                    "station_id": sessions.loc[idx, "station_id"],
                    "timestamp": slot,
                    "energy_kwh": float(energy_kwh),
                    "power_kw": float(energy_kwh / dt_hours),
                    "carbon_g_per_kwh": slot_row["carbon_g_per_kwh"],
                    "price_per_kwh": slot_row["price_per_kwh"],
                    "strategy": strategy,
                }
            )
    if not rows:
        return _empty_schedule(strategy)
    return pd.DataFrame(rows).sort_values(["timestamp", "session_id"]).reset_index(drop=True)


def _ordered_allocations(
    sessions: pd.DataFrame,
    remaining: np.ndarray,
    order: np.ndarray,
    site_capacity_kw: float,
    interval_minutes: int,
) -> dict[int, float]:
    site_remaining_kwh = site_capacity_kw * interval_minutes / 60
    allocations = {}
    for idx in order:
        per_slot = _slot_energy(sessions.loc[idx, "max_power_kw"], interval_minutes)
        energy = min(float(remaining[idx]), per_slot, site_remaining_kwh)
        allocations[int(idx)] = energy
        site_remaining_kwh -= energy
        if site_remaining_kwh <= 1e-7:
            break
    return allocations


def _equal_share_allocations(
    sessions: pd.DataFrame,
    remaining: np.ndarray,
    active: np.ndarray,
    site_capacity_kw: float,
    interval_minutes: int,
) -> dict[int, float]:
    site_remaining_kwh = site_capacity_kw * interval_minutes / 60
    per_session_site_share = site_remaining_kwh / max(len(active), 1)
    allocations = {}
    for idx in active:
        per_slot = _slot_energy(sessions.loc[idx, "max_power_kw"], interval_minutes)
        allocations[int(idx)] = min(float(remaining[idx]), per_slot, per_session_site_share)
    leftover = site_remaining_kwh - sum(allocations.values())
    if leftover > 1e-7:
        for idx in active:
            room = min(float(remaining[idx]), _slot_energy(sessions.loc[idx, "max_power_kw"], interval_minutes)) - allocations[int(idx)]
            extra = min(room, leftover)
            allocations[int(idx)] += extra
            leftover -= extra
            if leftover <= 1e-7:
                break
    return allocations


def _energy(session: pd.Series, use_predictions: bool) -> float:
    column = "predicted_energy_kwh" if use_predictions and "predicted_energy_kwh" in session else "energy_kwh"
    return max(float(session[column]), 0.0)


def _deadline(session: pd.Series, use_predictions: bool) -> pd.Timestamp:
    column = "predicted_departure_time" if use_predictions and "predicted_departure_time" in session else "departure_time"
    return pd.Timestamp(session[column])


def _empty_schedule(strategy: str) -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "session_id",
            "station_id",
            "timestamp",
            "energy_kwh",
            "power_kw",
            "carbon_g_per_kwh",
            "price_per_kwh",
            "strategy",
        ]
    )
