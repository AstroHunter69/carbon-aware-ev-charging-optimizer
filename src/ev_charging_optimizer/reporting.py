from __future__ import annotations

from pathlib import Path

import pandas as pd

from .calibration import ControllerCalibration
from .models import EvaluationSplit, UncertaintyCalibration


def write_results_report(
    output_path: str | Path,
    comparison: pd.DataFrame,
    split: EvaluationSplit,
    calibration: UncertaintyCalibration,
    dataset_label: str,
    carbon_price_label: str,
    site_capacity_kw: float,
    n_sessions: int,
    model_benchmark: pd.DataFrame | None = None,
    controller_calibration: ControllerCalibration | None = None,
) -> None:
    """Write a compact methodology and results report for the latest run."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ml_mpc = comparison.loc["ml_mpc"] if "ml_mpc" in comparison.index else pd.Series(dtype=float)
    uncontrolled = (
        comparison.loc["uncontrolled"] if "uncontrolled" in comparison.index else pd.Series(dtype=float)
    )

    lines = [
        "# Carbon-Aware EV Charging Optimizer Results",
        "",
        "## Run Configuration",
        "",
        f"- Dataset: {dataset_label}",
        f"- Sessions after normalization: {n_sessions}",
        f"- Carbon/price signal: {carbon_price_label}",
        f"- Site capacity limit: {site_capacity_kw:.1f} kW",
        f"- Uncertainty method: {calibration.method}",
    ]
    if calibration.method == "conformal":
        lines.append(f"- Conformal calibration quantile: {calibration.quantile:.2f}")
    lines.extend(
        [
            f"- Energy safety margin: {calibration.energy_safety_margin_kwh:.2f} kWh",
            f"- Departure safety margin: {calibration.departure_safety_margin_min:.1f} min",
        ]
    )
    if controller_calibration is not None:
        lines.extend(
            [
                f"- Controller service target: {controller_calibration.target_service_pct:.1f}%",
                f"- Selected energy-margin scale: {controller_calibration.energy_scale:.2f}",
                f"- Selected departure-margin scale: {controller_calibration.departure_scale:.2f}",
                f"- Selected deadline urgency weight: {controller_calibration.deadline_weight:.2f}",
                f"- Controller calibration selection rule: {controller_calibration.selected_by}",
            ]
        )
    lines.extend(
        [
            "",
            "## Prediction Performance",
            "",
            "| Target | Validation MAE | Validation R2 | Test MAE | Test R2 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for target in split.test_report.mae:
        lines.append(
            f"| {target} | "
            f"{split.validation_report.mae[target]:.3f} | "
            f"{split.validation_report.r2[target]:.3f} | "
            f"{split.test_report.mae[target]:.3f} | "
            f"{split.test_report.r2[target]:.3f} |"
        )

    if model_benchmark is not None and not model_benchmark.empty:
        lines.extend(
            [
                "",
                "## Baseline Comparison",
                "",
                "| Model | Split | Target | MAE | R2 |",
                "|---|---|---|---:|---:|",
            ]
        )
        ordered = model_benchmark.sort_values(["split", "target", "model"])
        for row in ordered.to_dict("records"):
            lines.append(
                f"| {row['model']} | {row['split']} | {row['target']} | "
                f"{row['mae']:.3f} | {row['r2']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## Schedule Results",
            "",
            "| Strategy | Delivered kWh | Peak kW | Carbon kg | Cost | Fully served % |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for strategy, row in comparison.iterrows():
        lines.append(
            f"| {strategy} | "
            f"{row['delivered_kwh']:.2f} | "
            f"{row['peak_kw']:.2f} | "
            f"{row['carbon_kg']:.2f} | "
            f"{row['energy_cost']:.2f} | "
            f"{row['sessions_fully_served_pct']:.1f} |"
        )

    if not ml_mpc.empty and not uncontrolled.empty:
        lines.extend(
            [
                "",
                "## ML-MPC Headline",
                "",
                (
                    f"Compared with uncontrolled charging, ML-MPC reduced peak demand by "
                    f"{ml_mpc.get('peak_reduction_pct', 0):.1f}%, total emissions by "
                    f"{ml_mpc.get('carbon_reduction_pct', 0):.1f}%, average carbon intensity by "
                    f"{ml_mpc.get('carbon_intensity_reduction_pct', 0):.1f}%, and total cost by "
                    f"{ml_mpc.get('cost_reduction_pct', 0):.1f}% while fully serving "
                    f"{ml_mpc.get('sessions_fully_served_pct', 0):.1f}% of sessions."
                ),
            ]
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            (
                "The model is supervised: it learns session energy demand and dwell time "
                "from historical charging sessions, then the optimizer uses those predictions "
                "inside an online receding-horizon controller. The controller only sees vehicles "
                "that have already arrived, applies the first optimized charging action, and "
                "re-solves at the next time step."
            ),
            "",
            (
                "The uncertainty layer is calibrated only on the validation period. This keeps "
                "the test period reserved for final evaluation and makes the reported smart "
                "charging results closer to a deployable setting."
            ),
            "",
            (
                "The baseline comparison is included deliberately. On real ACN-Data, simple "
                "station/user historical averages can be difficult to beat, so the benchmark "
                "helps separate a working optimization pipeline from genuinely useful demand "
                "prediction."
            ),
        ]
    )
    if "eGRID" in carbon_price_label:
        lines.extend(
            [
                "",
                "## Carbon Signal Note",
                "",
                (
                    "The eGRID profile uses an annual average attributional carbon factor. "
                    "It is suitable for estimating total emissions with a transparent public "
                    "factor, but it is not an hourly marginal emissions signal. Therefore, "
                    "carbon-intensity reduction should not be interpreted as time-shifting "
                    "into cleaner hours in this run; hourly marginal analysis requires a "
                    "source such as WattTime, Electricity Maps, CAISO fuel-mix processing, "
                    "or another time-resolved grid-emissions dataset."
                ),
            ]
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
