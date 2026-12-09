"""Run the four stage-1-cap × ratio-max configurations and write the comparison report."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
PYTHON = sys.executable

CONFIGS = (
    ("A", False, 1.00),
    ("B", True, 1.00),
    ("C", False, 1.25),
    ("D", True, 1.25),
)


def _run(letter: str, cap: bool, ratio_max: float, first: bool) -> None:
    command = [
        PYTHON,
        "-m",
        "src.main",
        "--skip-preprocessing",
        "--run-name",
        letter,
        "--ratio-max",
        str(ratio_max),
    ]
    if cap:
        command.append("--stage1-cap")
    else:
        command.append("--no-stage1-cap")
    if not first:
        command.extend(
            [
                "--skip-features-stage1",
                "--skip-split-stage1",
                "--skip-model-stage1",
            ]
        )
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def _metric(block: dict | None, key: str):
    if not block:
        return None
    return block.get(key)


def _row(letter: str, cap: bool, ratio_max: float, split: str, report: dict) -> dict:
    delivered = report.get(split, {}).get("delivered_power") or {}
    stage1 = report.get(split, {}).get("stage1_power") or {}
    high = report.get(split, {}).get("stage1_high_wind") or {}
    frac = report.get(split, {}).get("frac_actual_above_available") or {}
    low = report.get(split, {}).get("low_power") or {}
    stopped = report.get(split, {}).get("stopped_derated") or {}
    return {
        "run": letter,
        "stage1_cap": cap,
        "ratio_max": ratio_max,
        "split": split,
        "delivered_mae": _metric(delivered, "mae"),
        "delivered_rmse": _metric(delivered, "rmse"),
        "delivered_bias": _metric(delivered, "bias"),
        "skill_vs_persistence": _metric(delivered, "skill_vs_persistence"),
        "persist_mae": _metric(delivered, "persist_mae"),
        "stage1_mae": _metric(stage1, "mae"),
        "stage1_bias": _metric(stage1, "bias"),
        "stage1_high_wind_mae": _metric(high, "mae"),
        "stage1_high_wind_bias": _metric(high, "bias"),
        "frac_actual_gt_available": frac.get("share"),
        "low_power_mae": _metric(low, "mae"),
        "stopped_derated_mae": _metric(stopped, "mae"),
        "train_share_correction_gt_1": (report.get("train_availability_correction") or {}).get("share_gt_1"),
    }


def _markdown_table(rows: list[dict], split: str) -> str:
    subset = [row for row in rows if row["split"] == split]
    headers = [
        "Run",
        "S1 cap",
        "Ratio cap",
        "MAE",
        "RMSE",
        "Skill",
        "S1 MAE",
        "S1 bias",
        "S1 MAE | ws>11",
        "S1 bias | ws>11",
        "actual>avail",
        "MAE P<10% rated",
        "MAE stopped/derated",
    ]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in subset:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["run"],
                    "yes" if row["stage1_cap"] else "no",
                    f"{row['ratio_max']:.2f}",
                    f"{row['delivered_mae']:.4f}" if row["delivered_mae"] is not None else "",
                    f"{row['delivered_rmse']:.4f}" if row["delivered_rmse"] is not None else "",
                    f"{row['skill_vs_persistence']:.4f}" if row["skill_vs_persistence"] is not None else "",
                    f"{row['stage1_mae']:.4f}" if row["stage1_mae"] is not None else "",
                    f"{row['stage1_bias']:.4f}" if row["stage1_bias"] is not None else "",
                    f"{row['stage1_high_wind_mae']:.4f}" if row["stage1_high_wind_mae"] is not None else "",
                    f"{row['stage1_high_wind_bias']:.4f}" if row["stage1_high_wind_bias"] is not None else "",
                    f"{row['frac_actual_gt_available']:.4f}" if row["frac_actual_gt_available"] is not None else "",
                    f"{row['low_power_mae']:.4f}" if row["low_power_mae"] is not None else "",
                    f"{row['stopped_derated_mae']:.4f}" if row["stopped_derated_mae"] is not None else "",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _best_run(rows: list[dict], split: str) -> str:
    subset = [row for row in rows if row["split"] == split and row["delivered_mae"] is not None]
    if not subset:
        return "unknown"
    return min(subset, key=lambda row: row["delivered_mae"])["run"]


def _plot_histograms(reports: dict[str, dict]) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for letter, color in (("A", "steelblue"), ("D", "darkorange")):
        hist = (reports.get(letter) or {}).get("train_availability_correction") or {}
        bins = hist.get("bins")
        counts = hist.get("counts")
        if not bins or not counts:
            continue
        widths = [bins[i + 1] - bins[i] for i in range(len(counts))]
        ax.bar(
            bins[:-1],
            counts,
            width=widths,
            align="edge",
            alpha=0.45,
            color=color,
            label=f"{letter} ratio_max={reports[letter].get('ratio_max')}",
        )
    ax.axvline(1.0, color="black", linestyle="--", lw=1)
    ax.set_xlabel("availability_correction")
    ax.set_ylabel("rows")
    ax.set_title("Train availability_correction: clip at 1.00 (A) vs 1.25 (D)")
    ax.legend()
    fig.tight_layout()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / "availability_correction_before_after.png", dpi=120)
    plt.close(fig)


def write_report(rows: list[dict], reports: dict[str, dict]) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _plot_histograms(reports)
    test_a = next((row for row in rows if row["run"] == "A" and row["split"] == "test"), {})
    test_d = next((row for row in rows if row["run"] == "D" and row["split"] == "test"), {})
    best_test = _best_run(rows, "test")
    best_val = _best_run(rows, "val")
    share_a = test_a.get("train_share_correction_gt_1")
    share_d = test_d.get("train_share_correction_gt_1")
    high_bias_a = test_a.get("stage1_high_wind_bias")
    high_bias_d = test_d.get("stage1_high_wind_bias")
    frac_a = test_a.get("frac_actual_gt_available")
    frac_d = test_d.get("frac_actual_gt_available")
    body = f"""# Rated-power ceiling and ratio-clipping fix

## What changed

- Stage 1 gained `ws_capped = wind_speed.clip(upper=12.5)` from the same contemporaneous `ws` already used as `wind_speed`. No future values. Raw `wind_speed` is still a feature.
- LightGBM stage 1 has a monotone constraint of `+1` on `ws_capped` only (index {reports.get('D', {}).get('run_name', 'D')}). Raw `wind_speed` is unconstrained so power is not forced up through cut-out.
- Stage 1 predictions are optionally clipped to `[0, 2150]` kW. `power_actual` is never clipped.
- Training-period `power_available` is out-of-fold over **five chronological timestamp folds**. Validation and test use the full-training stage 1 model.
- Stage 2 target is now `availability_correction` clipped to `[0, ratio_max]`. `availability_factor` remains `[0, 1]` for reporting. Values above 1 correct stage 1 under-prediction; they are not physical availability above 100%.
- Low-denominator rows (`power_available < 0.05 × 2050 kW`) set the ratio to 0 if `power_actual <= 0` and to 1 if `power_actual > 0`.
- Inference multiplies available power by the **uncapped-at-1** correction, then clips delivered power to `[0, 2150]` kW.
- Random seed remains **42**. Train / validation / test split is unchanged (through 2022 / 2023 / 2024).

## Evaluation table

### Validation (2023)

{_markdown_table(rows, "val")}

### Test (2024)

{_markdown_table(rows, "test")}

By-turbine and by-year metrics are in `output/{{A,B,C,D}}/evaluation.json`.
Plots: `output/{{run}}/stage1_calibration_test.png`, `output/{{run}}/stage1_residual_by_ws_test.png`, `output/{{run}}/availability_correction_hist.png`, and `output/availability_correction_before_after.png`.

## Did high-wind bias fall?

Test stage 1 bias for wind speed above 11 m/s: run A (no cap) **{high_bias_a}** kW vs run D (cap on) **{high_bias_d}** kW.
Overall test stage 1 bias: A **{test_a.get("stage1_bias")}** kW vs D **{test_d.get("stage1_bias")}** kW.

The 2150 kW cap only bites predictions above technical maximum. The monotone `ws_capped` feature is in every run, so A already includes that physical slope constraint.

## Did the fraction of ratios above 1 change?

Share of training `availability_correction` strictly above 1: run A (clip at 1.00) **{share_a}** vs run D (clip at 1.25) **{share_d}**.
Share of test rows with `power_actual > power_available`: A **{frac_a}** vs D **{frac_d}**.
The cap on stage 1 (B/D vs A/C) changes the denominator and therefore this fraction.

## Which run performed best end-to-end?

Lowest delivered MAE on validation: **{best_val}**. On test: **{best_test}**.
Test delivered MAE: A **{test_a.get("delivered_mae")}**, D **{test_d.get("delivered_mae")}**. Skill vs persistence: A **{test_a.get("skill_vs_persistence")}**, D **{test_d.get("skill_vs_persistence")}**.

## Remaining error

Compare test MAE on producing vs stopped/derated rows in the table. If stopped/derated MAE stays much larger than overall MAE, the leftover error is operational (outages, curtailment, icing) rather than a rated-power ceiling. If high-wind stage 1 bias remains large after the cap, the leftover is still stage 1 miscalibration below 2150 kW.

MLflow experiment: `kelmarsh_wind`, run names `A`, `B`, `C`, `D`.
"""
    (OUTPUT / "rated_power_and_ratio_fix.md").write_text(body, encoding="utf-8")
    (OUTPUT / "cap_ratio_comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(body)


def main() -> int:
    reports: dict[str, dict] = {}
    rows: list[dict] = []
    for index, (letter, cap, ratio_max) in enumerate(CONFIGS):
        _run(letter, cap, ratio_max, first=index == 0)
        path = OUTPUT / letter / "evaluation.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        reports[letter] = report
        for split in ("val", "test"):
            rows.append(_row(letter, cap, ratio_max, split, report))
    write_report(rows, reports)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
