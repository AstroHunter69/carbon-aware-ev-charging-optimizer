from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .calibration import apply_safety_margins, calibrate_controller_margins
from .data import (
    align_carbon_price_profile,
    fetch_acn_sessions,
    generate_synthetic_sessions,
    load_carbon_price_profile,
    load_sessions,
    make_carbon_price_profile,
    make_egrid_carbon_price_profile,
)
from .evaluation import compare_schedules, plot_load_profiles, plot_prediction_scatter
from .features import make_targets
from .models import benchmark_prediction_models, conformal_safety_margins, mae_safety_margins, train_validate_test
from .optimizer import OptimizerWeights, optimize_charging_lp, schedule_dispatch_policy, simulate_online_mpc
from .reporting import write_results_report
from .scheduler import SchedulerConfig, make_uncontrolled_schedule


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EV charging demand prediction and smart scheduling")
    parser.add_argument("--demo", action="store_true", help="Run with synthetic ACN-style sessions")
    parser.add_argument("--sessions", type=Path, help="Path to ACN-style CSV/JSON sessions")
    parser.add_argument("--acn-site", help="Fetch real ACN-Data for this site, e.g. caltech, jpl, office001")
    parser.add_argument("--acn-start", help="ACN fetch start timestamp, e.g. 2019-01-01")
    parser.add_argument("--acn-end", help="ACN fetch end timestamp, e.g. 2019-03-01")
    parser.add_argument("--acn-token-env", default="ACN_API_TOKEN", help="Environment variable holding ACN API token")
    parser.add_argument("--acn-timeseries", action="store_true", help="Include ACN charging time-series data")
    parser.add_argument("--save-sessions", type=Path, help="Optional CSV path for caching normalized sessions")
    parser.add_argument(
        "--carbon-price-profile",
        type=Path,
        help="CSV/JSON with timestamp, carbon_g_per_kwh, and price_per_kwh columns or common aliases",
    )
    parser.add_argument(
        "--egrid-summary",
        type=Path,
        help="EPA eGRID summary workbook used to build an annual-average carbon profile",
    )
    parser.add_argument("--egrid-subregion", default="CAMX", help="eGRID subregion acronym, e.g. CAMX")
    parser.add_argument(
        "--egrid-metric",
        choices=["CO2", "CO2e"],
        default="CO2",
        help="eGRID output emission-rate metric to use",
    )
    parser.add_argument("--site-capacity-kw", type=float, default=50.0)
    parser.add_argument("--carbon-weight", type=float, default=0.55)
    parser.add_argument("--price-weight", type=float, default=0.25)
    parser.add_argument("--deadline-weight", type=float, default=0.35)
    parser.add_argument("--peak-weight", type=float, default=4.0)
    parser.add_argument("--unmet-weight", type=float, default=1000.0)
    parser.add_argument(
        "--service-guard",
        action="store_true",
        help="Reserve current-slot capacity for deadline-risk sessions before MPC optimization",
    )
    parser.add_argument(
        "--service-guard-slack-slots",
        type=int,
        default=4,
        help="Predicted slots-left threshold used by --service-guard",
    )
    parser.add_argument(
        "--calibrate-controller",
        action="store_true",
        help="Tune energy/departure safety-margin scales on the validation period before test scheduling",
    )
    parser.add_argument(
        "--service-target-pct",
        type=float,
        default=95.0,
        help="Validation service target used by --calibrate-controller",
    )
    parser.add_argument(
        "--uncertainty-method",
        choices=["conformal", "mae"],
        default="conformal",
        help="Validation calibration used for controller safety margins",
    )
    parser.add_argument(
        "--uncertainty-quantile",
        type=float,
        default=0.9,
        help="One-sided validation quantile for conformal safety margins",
    )
    parser.add_argument(
        "--energy-safety-margin-kwh",
        type=float,
        default=None,
        help="Extra kWh added to ML energy predictions. Defaults to validation MAE.",
    )
    parser.add_argument(
        "--departure-safety-margin-min",
        type=float,
        default=None,
        help=(
            "Minutes added to predicted departure. Defaults to negative validation "
            "parking-duration MAE, which advances deadlines conservatively."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.acn_site:
        if not args.acn_start or not args.acn_end:
            raise ValueError("--acn-site requires --acn-start and --acn-end")
        sessions = fetch_acn_sessions(
            site=args.acn_site,
            start=args.acn_start,
            end=args.acn_end,
            token_env=args.acn_token_env,
            include_timeseries=args.acn_timeseries,
        )
        dataset_label = f"ACN-Data site={args.acn_site}, {args.acn_start} to {args.acn_end}"
    elif args.sessions:
        sessions = load_sessions(args.sessions)
        dataset_label = f"local sessions file: {args.sessions}"
    else:
        sessions = generate_synthetic_sessions()
        dataset_label = "synthetic ACN-style sessions"

    if args.save_sessions:
        args.save_sessions.parent.mkdir(parents=True, exist_ok=True)
        sessions.to_csv(args.save_sessions, index=False)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    split = train_validate_test(sessions)
    model_benchmark = benchmark_prediction_models(
        split.train_sessions,
        split.validation_sessions,
        split.test_sessions,
        split.validation_predictions,
        split.test_predictions,
    )
    test_sessions = split.test_sessions
    predictions = split.test_predictions
    if args.uncertainty_method == "conformal":
        calibration = conformal_safety_margins(
            make_targets(split.validation_sessions),
            split.validation_predictions,
            quantile=args.uncertainty_quantile,
        )
    else:
        calibration = mae_safety_margins(split.validation_report)
    margin = calibration.energy_safety_margin_kwh
    if args.energy_safety_margin_kwh is not None:
        margin = args.energy_safety_margin_kwh
    departure_margin = calibration.departure_safety_margin_min
    if args.departure_safety_margin_min is not None:
        departure_margin = args.departure_safety_margin_min

    profile_start = min(
        split.validation_sessions["arrival_time"].min(),
        test_sessions["arrival_time"].min(),
    ) - pd.Timedelta(hours=1)
    profile_end = max(
        split.validation_sessions["departure_time"].max(),
        test_sessions["departure_time"].max(),
    ) + pd.Timedelta(hours=1)
    if args.carbon_price_profile:
        profile = align_carbon_price_profile(load_carbon_price_profile(args.carbon_price_profile), profile_start, profile_end)
        carbon_price_label = f"external profile: {args.carbon_price_profile}"
    elif args.egrid_summary:
        profile = make_egrid_carbon_price_profile(
            profile_start,
            profile_end,
            args.egrid_summary,
            subregion=args.egrid_subregion,
            metric=args.egrid_metric,
        )
        carbon_price_label = (
            f"EPA eGRID 2019 {args.egrid_subregion} annual {args.egrid_metric} "
            "carbon factor with synthetic price profile"
        )
    else:
        profile = make_carbon_price_profile(profile_start, profile_end)
        carbon_price_label = "synthetic reproducible carbon/price profile"

    config = SchedulerConfig(site_capacity_kw=args.site_capacity_kw)
    controller_calibration = None
    controller_sweep = pd.DataFrame()
    ml_mpc_weights = OptimizerWeights(
        carbon=args.carbon_weight,
        price=args.price_weight,
        deadline=args.deadline_weight,
        peak=args.peak_weight,
        unmet=args.unmet_weight,
    )
    if args.calibrate_controller:
        controller_calibration, controller_sweep = calibrate_controller_margins(
            split.validation_sessions,
            split.validation_predictions,
            profile,
            config,
            base_energy_margin_kwh=margin,
            base_departure_margin_min=departure_margin,
            target_service_pct=args.service_target_pct,
            service_guard=args.service_guard,
            service_guard_slack_slots=args.service_guard_slack_slots,
        )
        margin = controller_calibration.energy_margin_kwh
        departure_margin = controller_calibration.departure_margin_min
        ml_mpc_weights = OptimizerWeights(
            carbon=args.carbon_weight,
            price=args.price_weight,
            deadline=controller_calibration.deadline_weight,
            peak=args.peak_weight,
            unmet=args.unmet_weight,
        )
    calibration.energy_safety_margin_kwh = margin
    calibration.departure_safety_margin_min = departure_margin

    scheduled_sessions = apply_safety_margins(
        test_sessions,
        predictions,
        margin,
        departure_margin,
    )
    schedules = {
        "uncontrolled": make_uncontrolled_schedule(scheduled_sessions, profile),
        "fcfs": schedule_dispatch_policy(
            scheduled_sessions, profile, "fcfs", site_capacity_kw=args.site_capacity_kw
        ),
        "earliest_deadline_first": schedule_dispatch_policy(
            scheduled_sessions, profile, "edf", site_capacity_kw=args.site_capacity_kw
        ),
        "equal_share": schedule_dispatch_policy(
            scheduled_sessions, profile, "equal_share", site_capacity_kw=args.site_capacity_kw
        ),
        "oracle_lp": optimize_charging_lp(
            scheduled_sessions,
            profile,
            config,
            use_predictions=False,
            strategy_name="oracle_lp",
        ),
        "ml_mpc": simulate_online_mpc(
            scheduled_sessions,
            profile,
            config,
            weights=ml_mpc_weights,
            service_guard=args.service_guard,
            service_guard_slack_slots=args.service_guard_slack_slots,
            strategy_name="ml_mpc",
        ),
    }
    comparison = compare_schedules(schedules, sessions=scheduled_sessions)

    flexibility = scheduled_sessions[
        [
            "arrival_time",
            "departure_time",
            "station_id",
            "energy_kwh",
            "raw_predicted_energy_kwh",
            "predicted_energy_kwh",
            "raw_predicted_departure_time",
            "predicted_departure_time",
            "actual_slack_hours",
            "predicted_slack_hours",
            "actual_deadline_risk",
            "predicted_deadline_risk",
        ]
    ].copy()

    metrics_path = args.output_dir / "metrics.csv"
    prediction_path = args.output_dir / "prediction_report.csv"
    benchmark_path = args.output_dir / "model_benchmark.csv"
    controller_calibration_path = args.output_dir / "controller_calibration.csv"
    uncertainty_path = args.output_dir / "uncertainty_report.csv"
    flexibility_path = args.output_dir / "flexibility_report.csv"
    report_path = args.output_dir / "results_report.md"

    comparison.to_csv(metrics_path)
    pd.DataFrame(
        [
            {"split": "validation", "target": target, "mae": split.validation_report.mae[target], "r2": split.validation_report.r2[target]}
            for target in split.validation_report.mae
        ]
        + [
            {"split": "test", "target": target, "mae": split.test_report.mae[target], "r2": split.test_report.r2[target]}
            for target in split.test_report.mae
        ]
    ).to_csv(prediction_path, index=False)
    model_benchmark.to_csv(benchmark_path, index=False)
    if not controller_sweep.empty:
        controller_sweep.to_csv(controller_calibration_path, index=False)
    pd.DataFrame(
        [
            {
                "method": calibration.method,
                "quantile": calibration.quantile,
                "energy_safety_margin_kwh": calibration.energy_safety_margin_kwh,
                "departure_safety_margin_min": calibration.departure_safety_margin_min,
                "residual": residual,
                "value": value,
            }
            for residual, value in calibration.residual_quantiles.items()
        ]
    ).to_csv(uncertainty_path, index=False)
    flexibility.to_csv(flexibility_path, index=False)
    schedule_dir = args.output_dir / "schedules"
    schedule_dir.mkdir(parents=True, exist_ok=True)
    for name, schedule in schedules.items():
        schedule.to_csv(schedule_dir / f"{name}.csv", index=False)
    schedules["uncontrolled"].to_csv(args.output_dir / "uncontrolled_schedule.csv", index=False)
    schedules["ml_mpc"].to_csv(args.output_dir / "smart_schedule.csv", index=False)

    plot_load_profiles(schedules, args.output_dir / "figures" / "load_profiles.png")
    plot_prediction_scatter(
        make_targets(test_sessions)["energy_kwh"],
        predictions["energy_kwh"],
        args.output_dir / "figures" / "energy_prediction.png",
    )
    write_results_report(
        report_path,
        comparison,
        split,
        calibration,
        dataset_label=dataset_label,
        carbon_price_label=carbon_price_label,
        site_capacity_kw=args.site_capacity_kw,
        n_sessions=len(sessions),
        model_benchmark=model_benchmark,
        controller_calibration=controller_calibration,
    )

    print("Prediction report")
    print(f"  energy safety margin: {margin:.2f} kWh, calibrated with {calibration.method}")
    print(f"  departure safety margin: {departure_margin:.1f} min, calibrated with {calibration.method}")
    if controller_calibration is not None:
        print(
            "  controller calibration: "
            f"energy_scale={controller_calibration.energy_scale:.2f}, "
            f"departure_scale={controller_calibration.departure_scale:.2f}, "
            f"deadline_weight={controller_calibration.deadline_weight:.2f}, "
            f"selected_by={controller_calibration.selected_by}"
        )
    for target in split.test_report.mae:
        print(f"  {target}: MAE={split.test_report.mae[target]:.2f}, R2={split.test_report.r2[target]:.2f}")
    print("\nSchedule comparison")
    print(comparison.round(3).to_string())
    print(f"\nWrote reports to {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
