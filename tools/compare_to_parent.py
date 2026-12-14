"""Paired weekly-block bootstrap of delivered-MAE difference. Never trains."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.experiment_specs import SPECS

N_BOOT = 1000
SEED = 42
MAE_IMPROVE = 0.15
TEST_REGRESS = 0.1
SLICE_REL = 0.10


def _forecast(exp_id: str, split: str) -> pl.DataFrame:
    path = ROOT / "experiments" / exp_id / "results" / f"forecast_{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pl.read_parquet(path)
    need = ["timestamp", "turbine_id", "power_actual", "power_pred"]
    missing = [name for name in need if name not in frame.columns]
    if missing:
        raise RuntimeError(f"{path} missing {missing}")
    return frame.with_columns(
        pl.col("timestamp").dt.strftime("%G-%V").alias("week"),
        (pl.col("power_pred") - pl.col("power_actual")).abs().alias("abs_err"),
    )


def _mae(frame: pl.DataFrame) -> float:
    clean = frame.filter(pl.col("power_actual").is_not_null() & pl.col("power_pred").is_not_null())
    if clean.height == 0:
        raise RuntimeError("no rows to score")
    return float(clean.get_column("abs_err").mean())


def _weekly_mae(frame: pl.DataFrame) -> dict[str, float]:
    clean = frame.filter(pl.col("power_actual").is_not_null() & pl.col("power_pred").is_not_null())
    grouped = clean.group_by("week").agg(pl.col("abs_err").mean().alias("mae"))
    return {row["week"]: float(row["mae"]) for row in grouped.to_dicts()}


def _bootstrap(parent: dict[str, float], child: dict[str, float], seed: int) -> dict:
    weeks = sorted(set(parent) & set(child))
    if not weeks:
        raise RuntimeError("no shared ISO weeks")
    diffs = np.array([child[w] - parent[w] for w in weeks], dtype=float)
    rng = np.random.default_rng(seed)
    samples = np.empty(N_BOOT, dtype=float)
    n = len(diffs)
    for i in range(N_BOOT):
        draw = rng.integers(0, n, size=n)
        samples[i] = float(diffs[draw].mean())
    point = float(diffs.mean())
    return {
        "n_weeks": n,
        "mean_diff_child_minus_parent": round(point, 6),
        "ci95": [round(float(np.percentile(samples, 2.5)), 6), round(float(np.percentile(samples, 97.5)), 6)],
        "n_boot": N_BOOT,
        "seed": seed,
    }


def _metrics(exp_id: str) -> dict:
    path = ROOT / "experiments" / exp_id / "results" / "metrics.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _delivered_mae(metrics: dict, split: str) -> float:
    return float(metrics[split]["delivered_power"]["mae"])


def _slice_summary(child: dict, parent: dict) -> dict:
    """Point MAE and row counts. The forecast files have no state column, so these slices are not bootstrapped."""
    summary = {}
    for split in ("val", "test"):
        summary[split] = {}
        delivered = child[split]["delivered_power"]
        summary[split]["delivered"] = {"rows": delivered.get("rows"), "mae": delivered.get("mae")}
        for key in ("stopped", "derated"):
            child_block = child[split].get(key) or {}
            parent_block = parent[split].get(key) or {}
            summary[split][key] = {
                "child_rows": child_block.get("rows"),
                "parent_rows": parent_block.get("rows"),
                "child_mae": child_block.get("mae"),
                "parent_mae": parent_block.get("mae"),
            }
    return summary


def _slice_mae(metrics: dict, split: str, key: str) -> float | None:
    block = metrics[split].get(key) or metrics[split].get("delivered_power", {}).get(key)
    if isinstance(block, dict) and "mae" in block:
        return float(block["mae"])
    nested = metrics[split].get("slices") or {}
    if key in nested and "mae" in nested[key]:
        return float(nested[key]["mae"])
    for candidate in (key, f"{key}_mae"):
        if candidate in metrics[split] and isinstance(metrics[split][candidate], (int, float)):
            return float(metrics[split][candidate])
    return None


def decide(child_id: str, parent_id: str | None) -> dict:
    child_metrics = _metrics(child_id)
    if parent_id is None:
        return {
            "child": child_id,
            "parent": None,
            "status": "BASELINE" if SPECS[child_id].get("assigns", {}).get("STATUS") == '"BASELINE"' else "PENDING",
            "note": "no parent comparison",
        }
    parent_metrics = _metrics(parent_id)
    val_child = _delivered_mae(child_metrics, "val")
    val_parent = _delivered_mae(parent_metrics, "val")
    test_child = _delivered_mae(child_metrics, "test")
    test_parent = _delivered_mae(parent_metrics, "test")
    val_improve = val_parent - val_child
    test_delta = test_child - test_parent

    bootstrap = {
        "val": _bootstrap(_weekly_mae(_forecast(parent_id, "val")), _weekly_mae(_forecast(child_id, "val")), SEED),
        "test": _bootstrap(_weekly_mae(_forecast(parent_id, "test")), _weekly_mae(_forecast(child_id, "test")), SEED),
    }

    status = "REJECTED"
    note = f"val MAE change {val_improve:+.4f} kW (positive = child better)"
    if abs(val_improve) < MAE_IMPROVE:
        status = "NO_MEANINGFUL_DIFFERENCE"
        note = f"val MAE within {MAE_IMPROVE} kW of parent ({val_improve:+.4f})"
    elif val_improve >= MAE_IMPROVE:
        status = "ACCEPTED"
        note = f"val MAE improved by {val_improve:.4f} kW"
        if test_delta > TEST_REGRESS:
            status = "INCONSISTENT"
            note = f"val improved {val_improve:.4f} kW but test MAE worsened by {test_delta:.4f} kW"
        else:
            for slice_name in ("stopped_only", "derated_only"):
                child_s = _slice_mae(child_metrics, "test", slice_name)
                parent_s = _slice_mae(parent_metrics, "test", slice_name)
                if child_s is None or parent_s is None or parent_s == 0:
                    continue
                if (child_s - parent_s) / parent_s > SLICE_REL:
                    status = "INCONSISTENT"
                    note = f"val improved but test {slice_name} MAE worsened by more than {SLICE_REL:.0%}"
                    break

    if SPECS[child_id].get("assigns", {}).get("STATUS") == '"ANALYSIS"':
        status = "ANALYSIS"

    payload = {
        "child": child_id,
        "parent": parent_id,
        "val_mae_child": val_child,
        "val_mae_parent": val_parent,
        "test_mae_child": test_child,
        "test_mae_parent": test_parent,
        "val_improve_kw": round(val_improve, 6),
        "test_delta_kw": round(test_delta, 6),
        "rule_status": status,
        "status": status,
        "note": note,
        "parent_decision": "pending_user",
        "parent_promoted_by_tool": False,
        "slice_bootstrap": "not_supported",
        "slices": _slice_summary(child_metrics, parent_metrics),
        "acceptance_rule": (
            f"RULE_STATUS uses a validation delivered-MAE improvement of >= {MAE_IMPROVE} kW "
            "and the inconsistency checks. No 0.3 kW clause. "
            "The 0.15 kW rule is the reported status, not an automatic parent gate. "
            "The parent of the next step changes only when the user says so."
        ),
    }
    dest = ROOT / "experiments" / child_id / "results"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "bootstrap.json").write_text(json.dumps(bootstrap, indent=2), encoding="utf-8")
    (dest / "decision.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare an experiment to its parent (results only)")
    parser.add_argument("child")
    parser.add_argument("--parent", default=None)
    args = parser.parse_args()
    parent = args.parent if args.parent is not None else SPECS.get(args.child, {}).get("parent")
    decision = decide(args.child, parent)
    print(json.dumps(decision, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
