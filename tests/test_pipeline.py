import os

import pandas as pd

from ev_charging_optimizer.calibration import calibrate_controller_margins
from ev_charging_optimizer.data import (
    align_carbon_price_profile,
    extract_egrid_subregion_carbon_factor,
    fetch_acn_sessions,
    generate_synthetic_sessions,
    load_carbon_price_profile,
    make_egrid_carbon_price_profile,
    make_carbon_price_profile,
)
from ev_charging_optimizer.features import SessionFeatureTransformer, attach_predictions
from ev_charging_optimizer.models import benchmark_prediction_models, conformal_safety_margins, train_and_evaluate
from ev_charging_optimizer.optimizer import optimize_charging_lp, schedule_dispatch_policy, simulate_online_mpc
from ev_charging_optimizer.scheduler import SchedulerConfig, make_uncontrolled_schedule, schedule_sessions


def test_training_pipeline_produces_predictions():
    sessions = generate_synthetic_sessions(n_sessions=180, seed=2)
    _, report, test_sessions, predictions = train_and_evaluate(sessions)
    assert len(predictions) == len(test_sessions)
    assert report.mae["energy_kwh"] > 0
    assert (predictions["energy_kwh"] > 0).all()


def test_feature_transformer_adds_train_only_historical_features():
    sessions = generate_synthetic_sessions(n_sessions=90, seed=22)
    train = sessions.iloc[:60].copy()
    test = sessions.iloc[60:].copy()
    transformer = SessionFeatureTransformer().fit(train)
    features = transformer.transform(test)
    assert "station_mean_energy_kwh" in features.columns
    assert "hour_day_mean_parking_duration_min" in features.columns
    assert features.notna().all().all()


def test_scheduler_respects_site_capacity():
    sessions = generate_synthetic_sessions(n_sessions=80, seed=4)
    _, _, test_sessions, predictions = train_and_evaluate(sessions)
    scheduled_sessions = attach_predictions(test_sessions, predictions)
    profile = make_carbon_price_profile(
        scheduled_sessions["arrival_time"].min() - pd.Timedelta(hours=1),
        scheduled_sessions["departure_time"].max() + pd.Timedelta(hours=1),
    )
    smart = schedule_sessions(scheduled_sessions, profile, SchedulerConfig(site_capacity_kw=30))
    by_slot = smart.groupby("timestamp")["power_kw"].sum()
    assert by_slot.max() <= 30.000001


def test_uncontrolled_baseline_delivers_energy():
    sessions = generate_synthetic_sessions(n_sessions=30, seed=8)
    profile = make_carbon_price_profile(sessions["arrival_time"].min(), sessions["departure_time"].max())
    uncontrolled = make_uncontrolled_schedule(sessions, profile)
    assert uncontrolled["energy_kwh"].sum() > 0


def test_lp_optimizer_and_dispatch_baseline_run():
    sessions = generate_synthetic_sessions(n_sessions=60, seed=10)
    _, _, test_sessions, predictions = train_and_evaluate(sessions)
    scheduled_sessions = attach_predictions(test_sessions, predictions)
    profile = make_carbon_price_profile(
        scheduled_sessions["arrival_time"].min() - pd.Timedelta(hours=1),
        scheduled_sessions["departure_time"].max() + pd.Timedelta(hours=1),
    )
    lp = optimize_charging_lp(scheduled_sessions, profile, SchedulerConfig(site_capacity_kw=40))
    edf = schedule_dispatch_policy(scheduled_sessions, profile, "edf", site_capacity_kw=40)
    assert lp["energy_kwh"].sum() > 0
    assert edf["energy_kwh"].sum() > 0
    assert lp.groupby("timestamp")["power_kw"].sum().max() <= 40.000001


def test_predictions_do_not_use_actual_departure_cap():
    sessions = generate_synthetic_sessions(n_sessions=10, seed=12)
    predictions = pd.DataFrame(
        {
            "energy_kwh": sessions["energy_kwh"],
            "parking_duration_min": sessions["parking_duration_min"] + 180,
            "charging_duration_min": sessions["charging_duration_min"],
        },
        index=sessions.index,
    )
    scheduled = attach_predictions(sessions, predictions)
    assert (scheduled["predicted_departure_time"] > scheduled["departure_time"]).any()


def test_online_mpc_runs_without_future_batch_dispatch():
    sessions = generate_synthetic_sessions(n_sessions=70, seed=16)
    _, _, test_sessions, predictions = train_and_evaluate(sessions)
    scheduled_sessions = attach_predictions(test_sessions, predictions)
    profile = make_carbon_price_profile(
        scheduled_sessions["arrival_time"].min() - pd.Timedelta(hours=1),
        scheduled_sessions["departure_time"].max() + pd.Timedelta(hours=1),
    )
    online = simulate_online_mpc(scheduled_sessions, profile, SchedulerConfig(site_capacity_kw=35))
    assert online["energy_kwh"].sum() > 0
    assert online.groupby("timestamp")["power_kw"].sum().max() <= 35.000001


def test_acn_fetch_requires_token():
    old_token = os.environ.pop("ACN_API_TOKEN", None)
    try:
        fetch_acn_sessions("caltech", "2019-01-01", "2019-01-02")
    except ValueError as exc:
        assert "Missing ACN API token" in str(exc)
    else:
        raise AssertionError("Expected missing-token ValueError")
    finally:
        if old_token is not None:
            os.environ["ACN_API_TOKEN"] = old_token


def test_carbon_price_loader_accepts_common_aliases(tmp_path=None):
    if tmp_path is None:
        from pathlib import Path
        import tempfile

        tmp_path = Path(tempfile.mkdtemp())
    path = tmp_path / "signal.csv"
    pd.DataFrame(
        {
            "datetime": ["2025-01-01 00:00", "2025-01-01 01:00"],
            "carbon_intensity": [310, 260],
            "lmp_usd_per_mwh": [80, 50],
        }
    ).to_csv(path, index=False)
    loaded = load_carbon_price_profile(path)
    assert list(loaded.columns) == ["timestamp", "carbon_g_per_kwh", "price_per_kwh"]
    assert loaded.loc[0, "price_per_kwh"] == 0.08
    aligned = align_carbon_price_profile(
        loaded,
        pd.Timestamp("2025-01-01 00:00"),
        pd.Timestamp("2025-01-01 01:00"),
    )
    assert len(aligned) == 5
    assert aligned["carbon_g_per_kwh"].notna().all()


def test_egrid_carbon_profile_extracts_subregion_factor(tmp_path=None):
    if tmp_path is None:
        from pathlib import Path
        import tempfile

        tmp_path = Path(tempfile.mkdtemp())
    path = tmp_path / "egrid_summary.xlsx"
    table = pd.DataFrame([[None] * 18 for _ in range(6)])
    table.iloc[4, 1] = "CAMX"
    table.iloc[4, 3] = 453.209
    table.iloc[4, 6] = 455.251
    with pd.ExcelWriter(path) as writer:
        table.to_excel(writer, sheet_name="Table 1", header=False, index=False)
    factor = extract_egrid_subregion_carbon_factor(path, "CAMX", metric="CO2")
    assert round(factor, 1) == 205.6
    profile = make_egrid_carbon_price_profile(
        pd.Timestamp("2019-01-01"),
        pd.Timestamp("2019-01-01 01:00"),
        path,
    )
    assert profile["carbon_g_per_kwh"].nunique() == 1


def test_conformal_margins_are_one_sided():
    truth = pd.DataFrame(
        {
            "energy_kwh": [10.0, 15.0, 8.0, 20.0],
            "parking_duration_min": [240.0, 300.0, 180.0, 360.0],
            "charging_duration_min": [100.0, 120.0, 80.0, 150.0],
        }
    )
    pred = pd.DataFrame(
        {
            "energy_kwh": [8.0, 16.0, 7.0, 17.0],
            "parking_duration_min": [260.0, 280.0, 210.0, 390.0],
            "charging_duration_min": [90.0, 160.0, 70.0, 140.0],
        }
    )
    calibration = conformal_safety_margins(truth, pred, quantile=0.9)
    assert calibration.energy_safety_margin_kwh > 0
    assert calibration.departure_safety_margin_min < 0
    assert "energy_underprediction_kwh" in calibration.residual_quantiles


def test_prediction_benchmark_compares_baseline_and_ml():
    sessions = generate_synthetic_sessions(n_sessions=160, seed=24)
    _, _, test_sessions, predictions = train_and_evaluate(sessions)
    train = sessions.iloc[:80].copy()
    validation = sessions.iloc[80:120].copy()
    validation_predictions = predictions.iloc[: len(validation)].reset_index(drop=True)
    validation_predictions.index = validation.index
    test = test_sessions.iloc[:40].copy()
    test_predictions = predictions.iloc[: len(test)].copy()
    benchmark = benchmark_prediction_models(train, validation, test, validation_predictions, test_predictions)
    assert set(benchmark["model"]) == {"historical_baseline", "ml_model"}
    assert set(benchmark["split"]) == {"validation", "test"}


def test_controller_calibration_returns_validation_sweep():
    sessions = generate_synthetic_sessions(n_sessions=80, seed=31)
    _, _, validation_sessions, validation_predictions = train_and_evaluate(sessions)
    validation_sessions = validation_sessions.iloc[:20].copy()
    validation_predictions = validation_predictions.iloc[:20].copy()
    profile = make_carbon_price_profile(
        validation_sessions["arrival_time"].min() - pd.Timedelta(hours=1),
        validation_sessions["departure_time"].max() + pd.Timedelta(hours=1),
    )
    calibration, sweep = calibrate_controller_margins(
        validation_sessions,
        validation_predictions,
        profile,
        SchedulerConfig(site_capacity_kw=30),
        base_energy_margin_kwh=2.0,
        base_departure_margin_min=-60.0,
        target_service_pct=80.0,
        energy_scales=(0.0, 1.0),
        departure_scales=(0.0, 1.0),
        deadline_weights=(1.0, 3.0),
    )
    assert len(sweep) == 8
    assert calibration.selected_by in {"service_target_then_tradeoff_score", "highest_service_available"}
    assert {"energy_margin_kwh", "departure_margin_min", "deadline_weight", "sessions_fully_served_pct"}.issubset(sweep.columns)
