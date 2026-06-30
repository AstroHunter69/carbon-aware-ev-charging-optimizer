from __future__ import annotations

from dataclasses import dataclass
import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import TARGET_COLUMNS, SessionFeatureTransformer, make_targets


@dataclass
class ModelReport:
    mae: dict[str, float]
    r2: dict[str, float]


@dataclass
class UncertaintyCalibration:
    method: str
    quantile: float
    energy_safety_margin_kwh: float
    departure_safety_margin_min: float
    residual_quantiles: dict[str, float]


@dataclass
class EvaluationSplit:
    model: "DemandPredictor"
    validation_report: ModelReport
    test_report: ModelReport
    train_sessions: pd.DataFrame
    validation_sessions: pd.DataFrame
    validation_predictions: pd.DataFrame
    test_sessions: pd.DataFrame
    test_predictions: pd.DataFrame


class DemandPredictor:
    """Supervised model for session energy, dwell time, and charge completion."""

    def __init__(self, model_type: str = "hist_gradient_boosting", random_state: int = 7):
        if model_type == "random_forest":
            estimator = RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=4,
                random_state=random_state,
                n_jobs=-1,
            )
            self.pipeline = Pipeline([("features", SessionFeatureTransformer()), ("model", estimator)])
        else:
            estimator = MultiOutputRegressor(
                HistGradientBoostingRegressor(
                    max_iter=220,
                    learning_rate=0.055,
                    l2_regularization=0.04,
                    random_state=random_state,
                )
            )
            self.pipeline = Pipeline(
                [
                    ("features", SessionFeatureTransformer()),
                    ("scaler", StandardScaler()),
                    ("model", estimator),
                ]
            )

    def fit(self, sessions: pd.DataFrame) -> "DemandPredictor":
        self.pipeline.fit(sessions, make_targets(sessions))
        return self

    def predict(self, sessions: pd.DataFrame) -> pd.DataFrame:
        raw = self.pipeline.predict(sessions)
        predictions = pd.DataFrame(raw, columns=TARGET_COLUMNS, index=sessions.index)
        predictions["energy_kwh"] = predictions["energy_kwh"].clip(lower=0.5)
        predictions["parking_duration_min"] = predictions["parking_duration_min"].clip(lower=30)
        predictions["charging_duration_min"] = predictions["charging_duration_min"].clip(lower=15)
        return predictions


class HistoricalBaselinePredictor:
    """Simple train-only station/user historical-average baseline."""

    def __init__(self):
        self.global_mean_: pd.Series = pd.Series(dtype=float)
        self.station_mean_: pd.DataFrame = pd.DataFrame()
        self.user_mean_: pd.DataFrame = pd.DataFrame()
        self.hour_day_mean_: pd.DataFrame = pd.DataFrame()

    def fit(self, sessions: pd.DataFrame) -> "HistoricalBaselinePredictor":
        targets = make_targets(sessions)
        self.global_mean_ = targets.mean()
        self.station_mean_ = sessions.groupby("station_id")[TARGET_COLUMNS].mean()
        if "userID" in sessions:
            self.user_mean_ = sessions.groupby("userID")[TARGET_COLUMNS].mean()
        arrival = pd.to_datetime(sessions["arrival_time"])
        keyed = sessions.assign(arrival_dayofweek=arrival.dt.dayofweek, arrival_hour_bin=arrival.dt.hour)
        self.hour_day_mean_ = keyed.groupby(["arrival_dayofweek", "arrival_hour_bin"])[TARGET_COLUMNS].mean()
        return self

    def predict(self, sessions: pd.DataFrame) -> pd.DataFrame:
        pred = pd.DataFrame(index=sessions.index, columns=TARGET_COLUMNS, dtype=float)
        station_values = self.station_mean_.reindex(sessions["station_id"]).reset_index(drop=True)
        station_values.index = pred.index
        pred.loc[:, TARGET_COLUMNS] = station_values[TARGET_COLUMNS]
        if "userID" in sessions and not self.user_mean_.empty:
            user_values = self.user_mean_.reindex(sessions["userID"]).reset_index(drop=True)
            user_values.index = pred.index
            pred = pred.where(pred.notna(), user_values)
        arrival = pd.to_datetime(sessions["arrival_time"])
        hour_day_keys = pd.MultiIndex.from_arrays([arrival.dt.dayofweek, arrival.dt.hour])
        hour_day_values = self.hour_day_mean_.reindex(hour_day_keys).reset_index(drop=True)
        hour_day_values.index = pred.index
        pred = pred.where(pred.notna(), hour_day_values)
        for target in TARGET_COLUMNS:
            pred[target] = pred[target].fillna(self.global_mean_[target])
        pred["energy_kwh"] = pred["energy_kwh"].clip(lower=0.5)
        pred["parking_duration_min"] = pred["parking_duration_min"].clip(lower=30)
        pred["charging_duration_min"] = pred["charging_duration_min"].clip(lower=15)
        return pred


def temporal_train_test_split(sessions: pd.DataFrame, test_size: float = 0.25) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = sessions.sort_values("arrival_time").reset_index(drop=True)
    split = int(len(ordered) * (1 - test_size))
    return ordered.iloc[:split].copy(), ordered.iloc[split:].copy()


def temporal_train_validation_test_split(
    sessions: pd.DataFrame,
    validation_size: float = 0.15,
    test_size: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = sessions.sort_values("arrival_time").reset_index(drop=True)
    train_end = int(len(ordered) * (1 - validation_size - test_size))
    validation_end = int(len(ordered) * (1 - test_size))
    if train_end <= 0 or validation_end <= train_end:
        raise ValueError("Not enough sessions for temporal train/validation/test split.")
    return (
        ordered.iloc[:train_end].copy(),
        ordered.iloc[train_end:validation_end].copy(),
        ordered.iloc[validation_end:].copy(),
    )


def evaluate_predictions(truth: pd.DataFrame, pred: pd.DataFrame) -> ModelReport:
    return ModelReport(
        mae={
            target: float(mean_absolute_error(truth[target], pred[target]))
            for target in TARGET_COLUMNS
        },
        r2={
            target: float(r2_score(truth[target], pred[target]))
            if np.unique(truth[target]).size > 1
            else float("nan")
            for target in TARGET_COLUMNS
        },
    )


def conformal_safety_margins(
    truth: pd.DataFrame,
    pred: pd.DataFrame,
    quantile: float = 0.9,
) -> UncertaintyCalibration:
    """Estimate one-sided validation buffers for online charging control.

    Energy uses the upper quantile of under-prediction residuals. Departure uses
    the upper quantile of dwell-time over-prediction residuals and returns a
    negative value, so adding it to predicted departure advances the deadline.
    """
    if not 0 < quantile < 1:
        raise ValueError("quantile must be between 0 and 1")
    energy_under = (truth["energy_kwh"] - pred["energy_kwh"]).clip(lower=0)
    dwell_over = (pred["parking_duration_min"] - truth["parking_duration_min"]).clip(lower=0)
    charge_abs = (truth["charging_duration_min"] - pred["charging_duration_min"]).abs()
    residual_quantiles = {
        "energy_underprediction_kwh": float(np.quantile(energy_under, quantile)),
        "parking_overprediction_min": float(np.quantile(dwell_over, quantile)),
        "charging_absolute_error_min": float(np.quantile(charge_abs, quantile)),
    }
    return UncertaintyCalibration(
        method="conformal",
        quantile=quantile,
        energy_safety_margin_kwh=residual_quantiles["energy_underprediction_kwh"],
        departure_safety_margin_min=-residual_quantiles["parking_overprediction_min"],
        residual_quantiles=residual_quantiles,
    )


def mae_safety_margins(report: ModelReport) -> UncertaintyCalibration:
    """Legacy validation-MAE controller buffers."""
    return UncertaintyCalibration(
        method="mae",
        quantile=float("nan"),
        energy_safety_margin_kwh=2 * report.mae["energy_kwh"],
        departure_safety_margin_min=-report.mae["parking_duration_min"],
        residual_quantiles={
            "energy_mae_kwh": report.mae["energy_kwh"],
            "parking_duration_mae_min": report.mae["parking_duration_min"],
            "charging_duration_mae_min": report.mae["charging_duration_min"],
        },
    )


def train_and_evaluate(sessions: pd.DataFrame) -> tuple[DemandPredictor, ModelReport, pd.DataFrame, pd.DataFrame]:
    train, test = temporal_train_test_split(sessions)
    model = DemandPredictor().fit(train)
    pred = model.predict(test)
    report = evaluate_predictions(make_targets(test), pred)
    return model, report, test, pred


def train_validate_test(sessions: pd.DataFrame) -> EvaluationSplit:
    train, validation, test = temporal_train_validation_test_split(sessions)
    model = DemandPredictor().fit(train)
    validation_predictions = model.predict(validation)
    test_predictions = model.predict(test)
    validation_report = evaluate_predictions(make_targets(validation), validation_predictions)
    test_report = evaluate_predictions(make_targets(test), test_predictions)
    return EvaluationSplit(
        model=model,
        validation_report=validation_report,
        test_report=test_report,
        train_sessions=train,
        validation_sessions=validation,
        validation_predictions=validation_predictions,
        test_sessions=test,
        test_predictions=test_predictions,
    )


def benchmark_prediction_models(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    ml_validation_predictions: pd.DataFrame,
    ml_test_predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Compare the deployed ML model with a train-only historical baseline."""
    baseline = HistoricalBaselinePredictor().fit(train)
    rows = []
    for model_name, split_name, truth_sessions, predictions in [
        ("historical_baseline", "validation", validation, baseline.predict(validation)),
        ("historical_baseline", "test", test, baseline.predict(test)),
        ("ml_model", "validation", validation, ml_validation_predictions),
        ("ml_model", "test", test, ml_test_predictions),
    ]:
        report = evaluate_predictions(make_targets(truth_sessions), predictions)
        for target in TARGET_COLUMNS:
            rows.append(
                {
                    "model": model_name,
                    "split": split_name,
                    "target": target,
                    "mae": report.mae[target],
                    "r2": report.r2[target],
                }
            )
    return pd.DataFrame(rows)


def random_split_baseline_score(sessions: pd.DataFrame, test_size: float = 0.25) -> ModelReport:
    train, test = train_test_split(sessions, test_size=test_size, random_state=3)
    model = DemandPredictor(model_type="random_forest").fit(train)
    pred = model.predict(test)
    return evaluate_predictions(make_targets(test), pred)
