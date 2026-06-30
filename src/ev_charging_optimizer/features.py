from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


FEATURE_COLUMNS = [
    "arrival_hour",
    "arrival_hour_sin",
    "arrival_hour_cos",
    "arrival_dayofweek",
    "arrival_dayofweek_sin",
    "arrival_dayofweek_cos",
    "arrival_month",
    "arrival_dayofyear",
    "is_weekend",
    "station_id_code",
    "space_id_code",
    "user_id_code",
    "max_power_kw",
    "station_session_count",
    "station_mean_energy_kwh",
    "station_mean_parking_duration_min",
    "station_mean_charging_duration_min",
    "space_session_count",
    "space_mean_energy_kwh",
    "space_mean_parking_duration_min",
    "user_session_count",
    "user_mean_energy_kwh",
    "user_mean_parking_duration_min",
    "hour_day_session_count",
    "hour_day_mean_energy_kwh",
    "hour_day_mean_parking_duration_min",
]

TARGET_COLUMNS = ["energy_kwh", "parking_duration_min", "charging_duration_min"]


class SessionFeatureTransformer(BaseEstimator, TransformerMixin):
    """Build plug-in-time features with a station mapping fitted on training data."""

    def __init__(self):
        self.station_mapping_: dict[str, int] = {}
        self.space_mapping_: dict[str, int] = {}
        self.user_mapping_: dict[str, int] = {}
        self.unknown_station_code_: int = -1
        self.unknown_space_code_: int = -1
        self.unknown_user_code_: int = -1
        self.global_means_: dict[str, float] = {}
        self.station_history_: pd.DataFrame = pd.DataFrame()
        self.space_history_: pd.DataFrame = pd.DataFrame()
        self.user_history_: pd.DataFrame = pd.DataFrame()
        self.hour_day_history_: pd.DataFrame = pd.DataFrame()

    def fit(self, sessions: pd.DataFrame, y=None) -> "SessionFeatureTransformer":
        stations = sorted(sessions["station_id"].astype(str).unique())
        self.station_mapping_ = {station: idx for idx, station in enumerate(stations)}
        self.unknown_station_code_ = len(self.station_mapping_)
        spaces = sorted(_column_or_default(sessions, "space_id", sessions["station_id"]).astype(str).unique())
        self.space_mapping_ = {space: idx for idx, space in enumerate(spaces)}
        self.unknown_space_code_ = len(self.space_mapping_)
        users = sorted(_column_or_default(sessions, "userID", "unknown_user").astype(str).unique())
        self.user_mapping_ = {user: idx for idx, user in enumerate(users)}
        self.unknown_user_code_ = len(self.user_mapping_)

        targets = make_targets(sessions)
        self.global_means_ = {target: float(targets[target].mean()) for target in TARGET_COLUMNS}
        self.station_history_ = _aggregate_history(sessions, "station_id")
        self.space_history_ = _aggregate_history(
            sessions.assign(space_id=_column_or_default(sessions, "space_id", sessions["station_id"])),
            "space_id",
        )
        self.user_history_ = _aggregate_history(
            sessions.assign(userID=_column_or_default(sessions, "userID", "unknown_user")),
            "userID",
        )
        self.hour_day_history_ = _aggregate_history(
            sessions.assign(
                arrival_dayofweek=pd.to_datetime(sessions["arrival_time"]).dt.dayofweek,
                arrival_hour_bin=pd.to_datetime(sessions["arrival_time"]).dt.hour,
            ),
            ["arrival_dayofweek", "arrival_hour_bin"],
        )
        return self

    def transform(self, sessions: pd.DataFrame) -> pd.DataFrame:
        return make_features(
            sessions,
            station_mapping=self.station_mapping_,
            unknown_station_code=self.unknown_station_code_,
            space_mapping=self.space_mapping_,
            unknown_space_code=self.unknown_space_code_,
            user_mapping=self.user_mapping_,
            unknown_user_code=self.unknown_user_code_,
            global_means=self.global_means_,
            station_history=self.station_history_,
            space_history=self.space_history_,
            user_history=self.user_history_,
            hour_day_history=self.hour_day_history_,
        )


def make_features(
    sessions: pd.DataFrame,
    station_mapping: dict[str, int] | None = None,
    unknown_station_code: int = -1,
    space_mapping: dict[str, int] | None = None,
    unknown_space_code: int = -1,
    user_mapping: dict[str, int] | None = None,
    unknown_user_code: int = -1,
    global_means: dict[str, float] | None = None,
    station_history: pd.DataFrame | None = None,
    space_history: pd.DataFrame | None = None,
    user_history: pd.DataFrame | None = None,
    hour_day_history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    features = pd.DataFrame(index=sessions.index)
    arrival = pd.to_datetime(sessions["arrival_time"])
    features["arrival_hour"] = arrival.dt.hour + arrival.dt.minute / 60
    features["arrival_hour_sin"] = _cyclical_sin(features["arrival_hour"], 24)
    features["arrival_hour_cos"] = _cyclical_cos(features["arrival_hour"], 24)
    features["arrival_dayofweek"] = arrival.dt.dayofweek
    features["arrival_dayofweek_sin"] = _cyclical_sin(features["arrival_dayofweek"], 7)
    features["arrival_dayofweek_cos"] = _cyclical_cos(features["arrival_dayofweek"], 7)
    features["arrival_month"] = arrival.dt.month
    features["arrival_dayofyear"] = arrival.dt.dayofyear
    features["is_weekend"] = (features["arrival_dayofweek"] >= 5).astype(int)
    if station_mapping is None:
        station_mapping = {
            station: idx for idx, station in enumerate(sorted(sessions["station_id"].astype(str).unique()))
        }
        unknown_station_code = len(station_mapping)
    features["station_id_code"] = (
        sessions["station_id"].astype(str).map(station_mapping).fillna(unknown_station_code).astype(int)
    )
    space_id = _column_or_default(sessions, "space_id", sessions["station_id"]).astype(str)
    if space_mapping is None:
        space_mapping = {space: idx for idx, space in enumerate(sorted(space_id.unique()))}
        unknown_space_code = len(space_mapping)
    features["space_id_code"] = space_id.map(space_mapping).fillna(unknown_space_code).astype(int)
    user_id = _column_or_default(sessions, "userID", "unknown_user").astype(str)
    if user_mapping is None:
        user_mapping = {user: idx for idx, user in enumerate(sorted(user_id.unique()))}
        unknown_user_code = len(user_mapping)
    features["user_id_code"] = user_id.map(user_mapping).fillna(unknown_user_code).astype(int)
    features["max_power_kw"] = sessions["max_power_kw"].astype(float)

    if global_means is None:
        global_means = {target: float(sessions[target].mean()) for target in TARGET_COLUMNS}
    station_values = _lookup_history(sessions["station_id"].astype(str), station_history, global_means)
    features["station_session_count"] = station_values["session_count"].to_numpy()
    features["station_mean_energy_kwh"] = station_values["energy_kwh"].to_numpy()
    features["station_mean_parking_duration_min"] = station_values["parking_duration_min"].to_numpy()
    features["station_mean_charging_duration_min"] = station_values["charging_duration_min"].to_numpy()

    space_values = _lookup_history(space_id, space_history, global_means)
    features["space_session_count"] = space_values["session_count"].to_numpy()
    features["space_mean_energy_kwh"] = space_values["energy_kwh"].to_numpy()
    features["space_mean_parking_duration_min"] = space_values["parking_duration_min"].to_numpy()

    user_values = _lookup_history(user_id, user_history, global_means)
    features["user_session_count"] = user_values["session_count"].to_numpy()
    features["user_mean_energy_kwh"] = user_values["energy_kwh"].to_numpy()
    features["user_mean_parking_duration_min"] = user_values["parking_duration_min"].to_numpy()

    hour_day_keys = pd.MultiIndex.from_arrays(
        [features["arrival_dayofweek"], arrival.dt.hour],
        names=["arrival_dayofweek", "arrival_hour_bin"],
    )
    hour_day_values = _lookup_history(hour_day_keys, hour_day_history, global_means)
    features["hour_day_session_count"] = hour_day_values["session_count"].to_numpy()
    features["hour_day_mean_energy_kwh"] = hour_day_values["energy_kwh"].to_numpy()
    features["hour_day_mean_parking_duration_min"] = hour_day_values["parking_duration_min"].to_numpy()
    return features[FEATURE_COLUMNS]


def make_targets(sessions: pd.DataFrame) -> pd.DataFrame:
    return sessions[TARGET_COLUMNS].astype(float)


def attach_predictions(sessions: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    scheduled = sessions.copy()
    scheduled["predicted_energy_kwh"] = predictions["energy_kwh"].clip(lower=0.5)
    scheduled["predicted_parking_duration_min"] = predictions["parking_duration_min"].clip(lower=30)
    scheduled["predicted_charging_duration_min"] = predictions["charging_duration_min"].clip(lower=15)
    scheduled["predicted_departure_time"] = scheduled["arrival_time"] + pd.to_timedelta(
        scheduled["predicted_parking_duration_min"], unit="min"
    )
    scheduled = add_flexibility_features(
        scheduled,
        energy_column="predicted_energy_kwh",
        departure_column="predicted_departure_time",
        prefix="predicted_",
    )
    scheduled = add_flexibility_features(
        scheduled,
        energy_column="energy_kwh",
        departure_column="departure_time",
        prefix="actual_",
    )
    return scheduled


def add_flexibility_features(
    sessions: pd.DataFrame,
    energy_column: str = "energy_kwh",
    departure_column: str = "departure_time",
    prefix: str = "",
) -> pd.DataFrame:
    """Estimate per-session charging flexibility from energy, deadline, and charger power."""
    data = sessions.copy()
    dwell_hours = (
        pd.to_datetime(data[departure_column]) - pd.to_datetime(data["arrival_time"])
    ).dt.total_seconds() / 3600
    min_charge_hours = data[energy_column].astype(float) / data["max_power_kw"].astype(float)
    slack_hours = dwell_hours - min_charge_hours
    data[f"{prefix}available_hours"] = dwell_hours.clip(lower=0)
    data[f"{prefix}min_charge_hours"] = min_charge_hours.clip(lower=0)
    data[f"{prefix}slack_hours"] = slack_hours
    data[f"{prefix}minimum_average_power_kw"] = (
        data[energy_column].astype(float) / data[f"{prefix}available_hours"].clip(lower=0.25)
    )
    data[f"{prefix}deadline_risk"] = (data[f"{prefix}slack_hours"] < 0.5).astype(int)
    return data


def _aggregate_history(sessions: pd.DataFrame, group_columns: str | list[str]) -> pd.DataFrame:
    grouped = sessions.groupby(group_columns, dropna=False).agg(
        session_count=("energy_kwh", "size"),
        energy_kwh=("energy_kwh", "mean"),
        parking_duration_min=("parking_duration_min", "mean"),
        charging_duration_min=("charging_duration_min", "mean"),
    )
    if isinstance(group_columns, str):
        grouped.index = grouped.index.astype(str)
    return grouped


def _lookup_history(
    keys: pd.Series | pd.MultiIndex,
    history: pd.DataFrame | None,
    global_means: dict[str, float],
) -> pd.DataFrame:
    if history is None or history.empty:
        index = keys.index if isinstance(keys, pd.Series) else range(len(keys))
        return pd.DataFrame(
            {
                "session_count": 0.0,
                "energy_kwh": global_means.get("energy_kwh", 0.0),
                "parking_duration_min": global_means.get("parking_duration_min", 0.0),
                "charging_duration_min": global_means.get("charging_duration_min", 0.0),
            },
            index=index,
        )
    lookup_keys = keys.astype(str) if isinstance(keys, pd.Series) else keys
    values = history.reindex(lookup_keys)
    values = values.reset_index(drop=True)
    values["session_count"] = values["session_count"].fillna(0)
    for target in TARGET_COLUMNS:
        values[target] = values[target].fillna(global_means.get(target, 0.0))
    values["session_count"] = np.log1p(values["session_count"].clip(lower=0).astype(float))
    return values


def _column_or_default(sessions: pd.DataFrame, column: str, default) -> pd.Series:
    if column in sessions:
        fallback = "unknown" if isinstance(default, pd.Series) else default
        return sessions[column].fillna(fallback)
    if isinstance(default, pd.Series):
        return default
    return pd.Series(default, index=sessions.index)


def _cyclical_sin(values: pd.Series, period: float) -> pd.Series:
    return pd.Series(np.sin(2 * np.pi * values.astype(float) / period), index=values.index)


def _cyclical_cos(values: pd.Series, period: float) -> pd.Series:
    return pd.Series(np.cos(2 * np.pi * values.astype(float) / period), index=values.index)
