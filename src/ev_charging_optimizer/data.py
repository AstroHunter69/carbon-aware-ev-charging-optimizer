from __future__ import annotations

from pathlib import Path
import os

import numpy as np
import pandas as pd


ACN_RENAME_MAP = {
    "connectionTime": "arrival_time",
    "disconnectTime": "departure_time",
    "doneChargingTime": "done_charging_time",
    "kWhDelivered": "energy_kwh",
    "stationID": "station_id",
    "spaceID": "space_id",
}

CARBON_PRICE_ALIASES = {
    "time": "timestamp",
    "datetime": "timestamp",
    "date_time": "timestamp",
    "carbon_intensity": "carbon_g_per_kwh",
    "carbon_intensity_g_per_kwh": "carbon_g_per_kwh",
    "co2_g_per_kwh": "carbon_g_per_kwh",
    "emissions_g_per_kwh": "carbon_g_per_kwh",
    "price": "price_per_kwh",
    "energy_price": "price_per_kwh",
    "electricity_price": "price_per_kwh",
    "lmp": "price_per_kwh",
    "lmp_usd_per_mwh": "price_usd_per_mwh",
}

LB_PER_MWH_TO_G_PER_KWH = 0.45359237


def normalize_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize ACN-style sessions into the project schema."""
    data = df.rename(columns={k: v for k, v in ACN_RENAME_MAP.items() if k in df.columns}).copy()

    required = {"arrival_time", "departure_time", "energy_kwh"}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Missing required session columns: {missing}")

    for column in ["arrival_time", "departure_time", "done_charging_time"]:
        if column in data.columns:
            data[column] = pd.to_datetime(data[column], utc=True, errors="coerce").dt.tz_convert(None)

    if "done_charging_time" not in data.columns:
        data["done_charging_time"] = data["departure_time"]
    if "station_id" not in data.columns:
        data["station_id"] = "station_0"
    if "space_id" not in data.columns:
        data["space_id"] = data["station_id"]
    if "max_power_kw" not in data.columns:
        data["max_power_kw"] = 6.6

    data = data.dropna(subset=["arrival_time", "departure_time", "energy_kwh"])
    data = data[data["departure_time"] > data["arrival_time"]]
    data = data[data["energy_kwh"] > 0]
    data["station_id"] = data["station_id"].astype(str)
    data["space_id"] = data["space_id"].astype(str)
    data["max_power_kw"] = pd.to_numeric(data["max_power_kw"], errors="coerce").fillna(6.6)
    data["energy_kwh"] = pd.to_numeric(data["energy_kwh"], errors="coerce")
    data = data.dropna(subset=["energy_kwh"])

    data["parking_duration_min"] = (
        data["departure_time"] - data["arrival_time"]
    ).dt.total_seconds() / 60
    data["charging_duration_min"] = (
        data["done_charging_time"].clip(upper=data["departure_time"]) - data["arrival_time"]
    ).dt.total_seconds() / 60
    data["charging_duration_min"] = data["charging_duration_min"].clip(lower=15)

    return data.sort_values("arrival_time").reset_index(drop=True)


def load_sessions(path: str | Path) -> pd.DataFrame:
    """Load ACN-style sessions from CSV or JSON."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        raw = pd.read_csv(path)
    elif path.suffix.lower() in {".json", ".jsonl"}:
        raw = pd.read_json(path, lines=path.suffix.lower() == ".jsonl")
        if "sessions" in raw.columns and len(raw) == 1:
            raw = pd.DataFrame(raw.loc[0, "sessions"])
    else:
        raise ValueError(f"Unsupported session file format: {path.suffix}")
    return normalize_sessions(raw)


def load_carbon_price_profile(path: str | Path) -> pd.DataFrame:
    """Load measured or external carbon/price signals from CSV/JSON.

    The optimizer expects 15-minute-or-finer rows with ``timestamp``,
    ``carbon_g_per_kwh``, and ``price_per_kwh``. This loader accepts common
    aliases from grid APIs and market datasets, then normalizes to that schema.
    Prices in USD/MWh are converted to USD/kWh.
    """
    path = Path(path)
    if path.suffix.lower() == ".csv":
        raw = pd.read_csv(path)
    elif path.suffix.lower() in {".json", ".jsonl"}:
        raw = pd.read_json(path, lines=path.suffix.lower() == ".jsonl")
    else:
        raise ValueError(f"Unsupported carbon/price file format: {path.suffix}")

    data = raw.rename(
        columns={
            column: CARBON_PRICE_ALIASES.get(column, column)
            for column in raw.columns
        }
    ).copy()
    if "price_per_kwh" not in data.columns and "price_usd_per_mwh" in data.columns:
        data["price_per_kwh"] = pd.to_numeric(data["price_usd_per_mwh"], errors="coerce") / 1000

    required = {"timestamp", "carbon_g_per_kwh", "price_per_kwh"}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Missing required carbon/price columns: {missing}")

    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="coerce").dt.tz_convert(None)
    for column in ["carbon_g_per_kwh", "price_per_kwh"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["timestamp", "carbon_g_per_kwh", "price_per_kwh"])
    data = data.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    if data.empty:
        raise ValueError(f"No usable carbon/price rows found in {path}")
    return data[["timestamp", "carbon_g_per_kwh", "price_per_kwh"]].reset_index(drop=True)


def align_carbon_price_profile(
    profile: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    freq: str = "15min",
) -> pd.DataFrame:
    """Align an external signal to the optimizer time grid."""
    data = profile.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data = data.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    index = pd.date_range(pd.Timestamp(start).floor(freq), pd.Timestamp(end).ceil(freq), freq=freq)
    aligned = (
        data.set_index("timestamp")[["carbon_g_per_kwh", "price_per_kwh"]]
        .reindex(data.set_index("timestamp").index.union(index))
        .sort_index()
        .interpolate(method="time", limit_direction="both")
        .reindex(index)
        .ffill()
        .bfill()
    )
    aligned.index.name = "timestamp"
    return aligned.reset_index()


def extract_egrid_subregion_carbon_factor(
    summary_workbook: str | Path,
    subregion: str = "CAMX",
    metric: str = "CO2",
) -> float:
    """Extract an eGRID subregion output emission rate in g/kWh.

    eGRID summary tables report output emission rates in lb/MWh. This helper
    reads Table 1 from the EPA eGRID summary workbook and converts the selected
    subregion rate to g/kWh. ``CAMX`` is WECC California.
    """
    metric = metric.upper()
    if metric not in {"CO2", "CO2E"}:
        raise ValueError("metric must be 'CO2' or 'CO2e'")
    raw = pd.read_excel(summary_workbook, sheet_name="Table 1", header=None)
    acronym_col = 1
    co2_col = 3
    co2e_col = 6
    rows = raw[raw[acronym_col].astype(str).str.upper() == subregion.upper()]
    if rows.empty:
        raise ValueError(f"Subregion {subregion!r} not found in eGRID summary workbook.")
    value_lb_per_mwh = pd.to_numeric(
        rows.iloc[0, co2e_col if metric == "CO2E" else co2_col],
        errors="coerce",
    )
    if pd.isna(value_lb_per_mwh):
        raise ValueError(f"Could not parse {metric} emission rate for {subregion}.")
    return float(value_lb_per_mwh * LB_PER_MWH_TO_G_PER_KWH)


def make_egrid_carbon_price_profile(
    start: pd.Timestamp,
    end: pd.Timestamp,
    summary_workbook: str | Path,
    subregion: str = "CAMX",
    metric: str = "CO2",
    freq: str = "15min",
    seed: int = 11,
) -> pd.DataFrame:
    """Create a profile using EPA eGRID carbon and synthetic price.

    eGRID is annual attributional emissions data, not an hourly marginal signal.
    The resulting carbon series is therefore constant across time and should be
    labelled as an annual average carbon factor in reports.
    """
    profile = make_carbon_price_profile(start, end, freq=freq, seed=seed)
    profile["carbon_g_per_kwh"] = extract_egrid_subregion_carbon_factor(
        summary_workbook,
        subregion=subregion,
        metric=metric,
    )
    return profile


def fetch_acn_sessions(
    site: str,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    token: str | None = None,
    token_env: str = "ACN_API_TOKEN",
    include_timeseries: bool = False,
) -> pd.DataFrame:
    """Fetch real ACN-Data sessions through the optional acnportal client.

    ACN-Data requires an API token from the Caltech ACN-Data portal. The token is
    read from ``ACN_API_TOKEN`` by default so credentials are not stored in code.
    Common site names include ``caltech``, ``jpl``, and ``office001``.
    """
    api_token = token or os.getenv(token_env)
    if not api_token:
        raise ValueError(
            f"Missing ACN API token. Set {token_env}=<token> or pass token explicitly."
        )

    try:
        from acnportal.acndata import DataClient
    except ImportError as exc:
        raise ImportError(
            "Real ACN-Data download requires the optional 'acnportal' package. "
            "Install it with: python -m pip install acnportal"
        ) from exc

    client = DataClient(api_token)
    start_time = pd.Timestamp(start)
    end_time = pd.Timestamp(end)
    if start_time.tzinfo is None:
        start_time = start_time.tz_localize("UTC")
    if end_time.tzinfo is None:
        end_time = end_time.tz_localize("UTC")
    raw_sessions = client.get_sessions_by_time(
        site,
        start_time.to_pydatetime(),
        end_time.to_pydatetime(),
        timeseries=include_timeseries,
    )
    if not raw_sessions:
        raise ValueError(f"No ACN sessions returned for site={site!r}, start={start}, end={end}.")
    return normalize_sessions(pd.DataFrame(raw_sessions))


def generate_synthetic_sessions(n_sessions: int = 1200, seed: int = 7) -> pd.DataFrame:
    """Generate workplace-style ACN-compatible charging sessions."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2025-01-06 00:00:00")
    days = rng.integers(0, 120, size=n_sessions)
    day_starts = start + pd.to_timedelta(days, unit="D")

    is_weekend = pd.Series(day_starts).dt.dayofweek.to_numpy() >= 5
    arrival_hour = np.where(
        is_weekend,
        rng.normal(11.0, 2.0, n_sessions),
        rng.normal(8.7, 1.25, n_sessions),
    )
    arrival_hour = np.clip(arrival_hour, 5.5, 20.0)
    arrival_time = day_starts + pd.to_timedelta(arrival_hour, unit="h")

    stay_hours = np.where(
        is_weekend,
        rng.normal(3.2, 1.3, n_sessions),
        rng.normal(8.2, 2.0, n_sessions),
    )
    stay_hours = np.clip(stay_hours, 1.0, 13.5)
    departure_time = arrival_time + pd.to_timedelta(stay_hours, unit="h")

    charger_kw = rng.choice([3.3, 6.6, 7.2], p=[0.1, 0.75, 0.15], size=n_sessions)
    station_ids = np.array([f"station_{i:02d}" for i in range(1, 31)])
    station_id = rng.choice(station_ids, size=n_sessions)
    station_num = np.array([int(value.split("_")[1]) for value in station_id])
    station_factor = 2.5 * np.sin(station_num / 4.0)
    commute_need = 8.5 + 0.75 * np.maximum(10.5 - arrival_hour, 0)
    workday_factor = np.where(is_weekend, -3.0, 2.0)
    long_stay_bonus = np.maximum(stay_hours - 5.0, 0) * 0.85
    energy_kwh = np.clip(
        commute_need + workday_factor + station_factor + long_stay_bonus + rng.normal(0, 3.2, n_sessions),
        2.0,
        38.0,
    )
    charge_hours = np.minimum(stay_hours, energy_kwh / charger_kw + rng.normal(0.3, 0.2, n_sessions))
    done_charging_time = arrival_time + pd.to_timedelta(np.clip(charge_hours, 0.25, stay_hours), unit="h")

    raw = pd.DataFrame(
        {
            "connectionTime": arrival_time,
            "disconnectTime": departure_time,
            "doneChargingTime": done_charging_time,
            "kWhDelivered": energy_kwh,
            "stationID": station_id,
            "spaceID": station_id,
            "max_power_kw": charger_kw,
        }
    )
    return normalize_sessions(raw)


def make_carbon_price_profile(
    start: pd.Timestamp,
    end: pd.Timestamp,
    freq: str = "15min",
    seed: int = 11,
) -> pd.DataFrame:
    """Create a reproducible carbon-intensity and electricity-price time series."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start.floor(freq), end.ceil(freq), freq=freq)
    hour = index.hour + index.minute / 60
    solar_dip = -110 * np.exp(-0.5 * ((hour - 13) / 3.0) ** 2)
    evening_peak = 90 * np.exp(-0.5 * ((hour - 19) / 2.0) ** 2)
    carbon = 360 + solar_dip + evening_peak + rng.normal(0, 12, len(index))
    price = 0.14 + 0.12 * ((hour >= 16) & (hour <= 21)) - 0.035 * ((hour >= 10) & (hour <= 15))
    price = price + rng.normal(0, 0.006, len(index))
    return pd.DataFrame(
        {
            "timestamp": index,
            "carbon_g_per_kwh": np.clip(carbon, 120, 650),
            "price_per_kwh": np.clip(price, 0.04, 0.45),
        }
    )
