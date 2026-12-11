"""Compare exp_00 persistence_template with the template shift on exp_01 forecasts.

Reads exp_01. Writes only under experiments/exp_00/results/.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "experiments" / "exp_00" / "results"
KEYS = ["timestamp", "turbine_id"]


def _load(exp: str, split: str) -> pl.DataFrame:
    return pl.read_parquet(REPO / "experiments" / exp / "results" / f"forecast_{split}.parquet").with_columns(
        pl.col("turbine_id").cast(pl.Utf8)
    )


def _template_shift(forecast: pl.DataFrame) -> pl.DataFrame:
    labelled = forecast.filter(pl.col("power_actual").is_not_null() & pl.col("power_pred").is_not_null())
    return labelled.sort(KEYS).with_columns(
        pl.col("power_actual").shift(1).over("turbine_id").alias("template_pred")
    )


def _split_report(split: str) -> list[str]:
    exp01 = _load("exp_01", split)
    exp00 = _load("exp_00", split)
    only_01 = exp01.join(exp00.select(KEYS), on=KEYS, how="anti").height
    only_00 = exp00.join(exp01.select(KEYS), on=KEYS, how="anti").height
    shifted = _template_shift(exp01).select(KEYS + ["template_pred", "power_actual"])
    common = exp00.select(KEYS + ["power_pred", "power_actual"]).join(shifted, on=KEYS, how="inner", suffix="_01")
    both = common.filter(pl.col("power_pred").is_not_null() & pl.col("template_pred").is_not_null())
    differ = both.filter(pl.col("power_pred") != pl.col("template_pred")).height
    one_null = common.filter(pl.col("power_pred").is_null() != pl.col("template_pred").is_null()).height
    actual_differ = common.filter(
        (pl.col("power_actual") != pl.col("power_actual_01"))
        | (pl.col("power_actual").is_null() != pl.col("power_actual_01").is_null())
    ).height
    return [
        f"## {split}",
        "",
        f"Rows only in exp_01: {only_01}. Rows only in exp_00: {only_00}.",
        f"Common rows: {common.height}. power_actual differs: {actual_differ}.",
        f"Both persistence predictions present: {both.height}. Values differ: {differ}.",
        f"One persistence prediction is null: {one_null}.",
        "",
    ]


def main() -> None:
    lines = [
        "# exp_00 compared with exp_01",
        "",
        "exp_01 is read only. The template prediction is unclipped `power_actual` shifted one row",
        "inside exp_01 rows with non-null `power_actual` and non-null model `power_pred`.",
        "exp_00 `power_pred` is `persistence_template`.",
        "",
    ]
    for split in ("val", "test"):
        lines.extend(_split_report(split))
    text = "\n".join(lines)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "exp01_comparison.md").write_text(text, encoding="utf-8")
    summary = OUT_DIR / "run_summary.md"
    section = "\n## Comparison with exp_01\n\n" + text
    if summary.exists():
        summary.write_text(summary.read_text(encoding="utf-8") + section, encoding="utf-8")
    else:
        summary.write_text(section.lstrip(), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
