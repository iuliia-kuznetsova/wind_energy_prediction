"""Plot the 2023 Kelmarsh power curve from prepared SCADA/features. Read-only."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import plotly.graph_objects as go
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
EXP00_SCADA = ROOT / "experiments" / "exp_00" / "results" / "prepared" / "scada_merged.parquet"
EXP09_FEATURES = ROOT / "experiments" / "exp_09" / "results" / "prepared" / "features.parquet"
OUT_DIR = ROOT / "results" / "analysis" / "figures"

COLS = {
    "timestamp": "timestamp",
    "turbine": "turbine",
    "wind_speed": "ws",
    "power": "power_actual",
    "state": "state",
}
NORMAL_STATES = frozenset({"normal"})

WS_BIN_MS = 0.5
CURVE_MIN_BIN = 30
SCATTER_MAX = 20_000
SEED = 42


def resolve_data_path() -> Path:
    if EXP00_SCADA.exists():
        return EXP00_SCADA
    if EXP09_FEATURES.exists():
        return EXP09_FEATURES
    raise FileNotFoundError(
        f"Neither {EXP00_SCADA} nor {EXP09_FEATURES} exists."
    )


def require_columns(frame: pl.DataFrame, path: Path) -> None:
    missing = [name for name in COLS.values() if name not in frame.columns]
    if not missing:
        return
    print(f"data file: {path}")
    print(f"rows: {frame.height}")
    print("column names:")
    for name in frame.columns:
        print(f"  {name}")
    state_col = COLS["state"]
    if state_col in frame.columns:
        states = sorted(
            {str(v) for v in frame.get_column(state_col).unique().to_list() if v is not None}
        )
        print(f"unique {state_col}: {states}")
    else:
        print(f"unique {state_col}: column missing")
    raise SystemExit(
        f"COLS keys missing from file: {missing}. "
        "Adjust only COLS / NORMAL_STATES at the top of this script."
    )


def require_states(frame: pl.DataFrame) -> None:
    state_col = COLS["state"]
    found = {v for v in frame.get_column(state_col).unique().to_list()}
    found_str = {None if v is None else str(v) for v in found}
    if found_str & NORMAL_STATES or found & NORMAL_STATES:
        return
    print(f"unique {state_col}: {sorted(str(v) for v in found)}")
    print(f"NORMAL_STATES: {sorted(NORMAL_STATES)}")
    raise SystemExit(
        "No rows match NORMAL_STATES. "
        "Adjust only COLS / NORMAL_STATES at the top of this script."
    )


def year_expr(frame: pl.DataFrame) -> pl.Expr:
    if "year" in frame.columns:
        return pl.col("year")
    return pl.col(COLS["timestamp"]).dt.year()


def ws_bin_expr() -> pl.Expr:
    ws = pl.col(COLS["wind_speed"])
    return ((ws / WS_BIN_MS).floor() * WS_BIN_MS).alias("ws_bin")


def load(path: Path, year: int) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    frame = pl.read_parquet(path)
    print(f"data file: {path}")
    print(f"rows: {frame.height}")
    print("column names:")
    for name in frame.columns:
        print(f"  {name}")
    require_columns(frame, path)
    states = frame.get_column(COLS["state"]).unique().to_list()
    print(
        "unique state: "
        + str(sorted(states, key=lambda v: (v is None, str(v))))
    )
    require_states(frame)

    year_frame = frame.filter(year_expr(frame) == year)
    print(f"year {year} rows: {year_frame.height}")
    return frame, year_frame, year_frame.filter(pl.col(COLS["state"]).is_in(list(NORMAL_STATES)))


def fit_curve(normal: pl.DataFrame) -> pl.DataFrame:
    fitting = normal.filter(
        pl.col(COLS["power"]).is_not_null()
        & pl.col(COLS["wind_speed"]).is_not_null()
        & (pl.col(COLS["power"]) > 0)
        & (pl.col(COLS["wind_speed"]) > 0)
    ).with_columns(ws_bin_expr())
    curve = (
        fitting.group_by([COLS["turbine"], "ws_bin"])
        .agg(
            pl.col(COLS["power"]).median().alias("p_curve"),
            pl.len().alias("n_bin"),
        )
        .filter(pl.col("n_bin") >= CURVE_MIN_BIN)
        .sort([COLS["turbine"], "ws_bin"])
    )
    print(f"curve bins: {curve.height}")
    return curve


def example_row(normal: pl.DataFrame, curve: pl.DataFrame) -> None:
    joined = (
        normal.with_columns(ws_bin_expr())
        .join(curve, on=[COLS["turbine"], "ws_bin"], how="inner")
        .filter(pl.col("p_curve") > 0)
        .with_columns((pl.col(COLS["power"]) / pl.col("p_curve")).alias("ratio"))
    )
    if joined.height == 0:
        raise SystemExit("no overlapping rows for an example curve value")
    row = joined.sort(COLS["timestamp"]).row(joined.height // 2, named=True)
    print(f"example wind speed: {row[COLS['wind_speed']]}")
    print(f"example power: {row[COLS['power']]}")
    print(f"example curve value: {row['p_curve']}")
    print(f"example ratio: {row['ratio']}")
    print(f"example turbine: {row[COLS['turbine']]}")
    print(f"example timestamp: {row[COLS['timestamp']]}")


def scatter_sample(year_frame: pl.DataFrame) -> pl.DataFrame:
    known = year_frame.filter(
        pl.col(COLS["power"]).is_not_null() & pl.col(COLS["wind_speed"]).is_not_null()
    )
    if known.height <= SCATTER_MAX:
        return known
    return known.sample(n=SCATTER_MAX, seed=SEED, shuffle=True)


def build_figure(year: int, sample: pl.DataFrame, curve: pl.DataFrame) -> go.Figure:
    fig = go.Figure()
    state_order = ["normal", "derated", "stopped", "curtailed"]
    colors = {
        "normal": "#4C78A8",
        "derated": "#F58518",
        "stopped": "#E45756",
        "curtailed": "#54A24B",
    }
    present = [s for s in state_order if s in sample.get_column(COLS["state"]).unique().to_list()]
    extra = [
        s
        for s in sample.get_column(COLS["state"]).drop_nulls().unique().to_list()
        if s not in present
    ]
    for state in present + extra:
        part = sample.filter(pl.col(COLS["state"]) == state)
        fig.add_trace(
            go.Scattergl(
                x=part.get_column(COLS["wind_speed"]).to_list(),
                y=part.get_column(COLS["power"]).to_list(),
                mode="markers",
                name=str(state),
                marker={"size": 4, "opacity": 0.35, "color": colors.get(state, "#9D755D")},
                hovertemplate=(
                    "ws=%{x:.2f} m/s<br>power=%{y:.1f} kW<br>state="
                    + str(state)
                    + "<extra></extra>"
                ),
            )
        )
    for turbine in curve.get_column(COLS["turbine"]).unique().sort().to_list():
        part = curve.filter(pl.col(COLS["turbine"]) == turbine)
        fig.add_trace(
            go.Scatter(
                x=part.get_column("ws_bin").to_list(),
                y=part.get_column("p_curve").to_list(),
                mode="lines",
                name=f"T{turbine} median",
                line={"width": 2},
            )
        )
    fig.update_layout(
        title=f"Kelmarsh power curve, {year} (normal-state median overlay)",
        xaxis_title="Wind speed (m/s)",
        yaxis_title="Power (kW)",
        template="plotly_white",
        legend_title="State / turbine curve",
        hovermode="closest",
    )
    fig.update_xaxes(range=[0, 25])
    fig.update_yaxes(range=[0, 2200])
    return fig


def write_figure(fig: go.Figure, year: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    html_path = OUT_DIR / f"power_curve_{year}.html"
    png_path = OUT_DIR / f"power_curve_{year}.png"
    pdf_path = OUT_DIR / f"power_curve_{year}.pdf"
    fig.write_html(html_path, include_plotlyjs="cdn")
    print(f"wrote HTML: {html_path}")
    for path in (png_path, pdf_path):
        try:
            fig.write_image(path, width=1400, height=800, scale=2)
            print(f"wrote {path.suffix.upper().lstrip('.')}: {path}")
        except Exception as exc:
            print(f"{path.suffix.upper().lstrip('.')} export failed: {type(exc).__name__}: {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot the Kelmarsh power curve for one year")
    parser.add_argument("--year", type=int, default=2023)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    path = resolve_data_path()
    _full, year_frame, normal = load(path, args.year)
    print(f"normal {args.year} rows: {normal.height}")
    curve = fit_curve(normal)
    example_row(normal, curve)
    sample = scatter_sample(year_frame)
    print(f"scatter rows: {sample.height}")
    fig = build_figure(args.year, sample, curve)
    write_figure(fig, args.year)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
