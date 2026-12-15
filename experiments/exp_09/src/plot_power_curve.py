"""Plot the Kelmarsh power curve from prepared SCADA/features. Read-only."""

from __future__ import annotations

import argparse
from pathlib import Path

import plotly.graph_objects as go
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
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
CURVE_COLOR = "#2CA02C"
YEAR_FROM = 2016
YEAR_TO = 2023
WS_CURVE_MAX = 21.0
WS_CUTOUT_MS = 21.0
WS_AXIS_MAX = 25.0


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


def load(path: Path, year_from: int, year_to: int) -> tuple[pl.DataFrame, pl.DataFrame]:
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
    turbines = sorted(frame.get_column(COLS["turbine"]).unique().to_list())
    print(f"turbines: {turbines}")

    year = year_expr(frame)
    window = frame.filter((year >= year_from) & (year <= year_to))
    print(f"years {year_from}-{year_to} rows: {window.height}")
    normal = window.filter(pl.col(COLS["state"]).is_in(list(NORMAL_STATES)))
    return window, normal


def fit_curve(normal: pl.DataFrame) -> pl.DataFrame:
    fitting = normal.filter(
        pl.col(COLS["power"]).is_not_null()
        & pl.col(COLS["wind_speed"]).is_not_null()
        & (pl.col(COLS["power"]) > 0)
        & (pl.col(COLS["wind_speed"]) > 0)
        & (pl.col(COLS["wind_speed"]) < WS_CUTOUT_MS)
    ).with_columns(ws_bin_expr())
    curve = (
        fitting.group_by("ws_bin")
        .agg(
            pl.col(COLS["power"]).median().alias("p_curve"),
            pl.len().alias("n_bin"),
        )
        .filter(pl.col("n_bin") >= CURVE_MIN_BIN)
        .filter(pl.col("ws_bin") < WS_CUTOUT_MS)
        .sort("ws_bin")
    )
    curve = apply_cutout(curve)
    print(f"curve bins: {curve.height}")
    return curve


def apply_cutout(curve: pl.DataFrame) -> pl.DataFrame:
    """Median below cut-out; drop to zero at cut-out and stay zero afterwards."""
    median = curve.filter(pl.col("ws_bin") < WS_CUTOUT_MS).sort("ws_bin")
    if median.height == 0:
        raise SystemExit("no median power-curve bins below cut-out")
    last = float(median.get_column("p_curve")[-1])
    last_ws = float(median.get_column("ws_bin")[-1])
    extra_ws: list[float] = []
    extra_p: list[float] = []
    extra_n: list[int] = []
    if last_ws < WS_CUTOUT_MS:
        extra_ws.append(WS_CUTOUT_MS)
        extra_p.append(last)
        extra_n.append(0)
    extra_ws.extend([WS_CUTOUT_MS, WS_AXIS_MAX])
    extra_p.extend([0.0, 0.0])
    extra_n.extend([0, 0])
    tail = pl.DataFrame(
        {"ws_bin": extra_ws, "p_curve": extra_p, "n_bin": extra_n},
        schema={"ws_bin": pl.Float64, "p_curve": pl.Float64, "n_bin": pl.UInt32},
    )
    return pl.concat([median, tail], how="vertical")


def example_row(normal: pl.DataFrame, curve: pl.DataFrame) -> None:
    joined = (
        normal.with_columns(ws_bin_expr())
        .join(curve, on="ws_bin", how="inner")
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


def scatter_sample(window: pl.DataFrame) -> pl.DataFrame:
    known = window.filter(
        pl.col(COLS["power"]).is_not_null() & pl.col(COLS["wind_speed"]).is_not_null()
    )
    if known.height <= SCATTER_MAX:
        return known
    return known.sample(n=SCATTER_MAX, seed=SEED, shuffle=True)


def pick_curtailed_point(window: pl.DataFrame) -> dict | None:
    curtailed = window.filter(
        (pl.col(COLS["state"]) == "curtailed")
        & pl.col(COLS["power"]).is_not_null()
        & pl.col(COLS["wind_speed"]).is_not_null()
        & (pl.col(COLS["wind_speed"]) > 0)
        & (pl.col(COLS["wind_speed"]) <= WS_CURVE_MAX)
    )
    if curtailed.height == 0:
        print("no curtailed point available for projection")
        return None
    plateau = curtailed.filter(
        (pl.col(COLS["wind_speed"]) >= 10.0)
        & (pl.col(COLS["power"]) >= 800.0)
        & (pl.col(COLS["power"]) <= 1200.0)
    )
    source = plateau if plateau.height else curtailed
    med_ws = float(source.get_column(COLS["wind_speed"]).median())
    row = (
        source.with_columns((pl.col(COLS["wind_speed"]) - med_ws).abs().alias("_d"))
        .sort("_d")
        .drop("_d")
        .row(0, named=True)
    )
    print(
        "curtailed projection: "
        f"wind speed={row[COLS['wind_speed']]} "
        f"power={row[COLS['power']]} "
        f"turbine={row[COLS['turbine']]} "
        f"timestamp={row[COLS['timestamp']]}"
    )
    return row


def build_figure(
    year_from: int,
    year_to: int,
    sample: pl.DataFrame,
    curve: pl.DataFrame,
    curtailed_point: dict | None,
) -> go.Figure:
    fig = go.Figure()
    state_order = ["normal", "derated", "stopped", "curtailed"]
    colors = {
        "normal": "#4C78A8",
        "stopped": "#E45756",
        "derated": "#F2C14E",
        "curtailed": "#F58518",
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
    if curtailed_point is not None:
        ws = float(curtailed_point[COLS["wind_speed"]])
        power = float(curtailed_point[COLS["power"]])
        fig.add_trace(
            go.Scattergl(
                x=[ws, ws],
                y=[0.0, power],
                mode="lines",
                name="curtailed projection",
                line={"width": 1.5, "color": "#F58518", "dash": "dash"},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scattergl(
                x=[ws],
                y=[power],
                mode="markers",
                name="curtailed point",
                marker={"size": 11, "color": "#F58518", "line": {"width": 1.2, "color": "#333333"}},
                hovertemplate=(
                    f"ws={ws:.2f} m/s<br>power={power:.1f} kW<br>state=curtailed<extra></extra>"
                ),
                showlegend=False,
            )
        )
    fig.add_trace(
        go.Scattergl(
            x=curve.get_column("ws_bin").to_list(),
            y=curve.get_column("p_curve").to_list(),
            mode="lines",
            name="Power Curve",
            line={"width": 3.5, "color": CURVE_COLOR},
        )
    )
    fig.update_layout(
        title="Kelmarsh Wind Farm Power Production (2016-2023, all turbines)",
        xaxis_title="Wind speed (m/s)",
        yaxis_title="Power (kW)",
        template="plotly_white",
        hovermode="closest",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.18,
            "xanchor": "center",
            "x": 0.5,
            "title": None,
        },
        margin={"b": 90},
    )
    fig.update_xaxes(range=[0, 25])
    fig.update_yaxes(range=[0, 2200])
    return fig


def write_figure(fig: go.Figure, year_from: int, year_to: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"power_curve_{year_from}_{year_to}"
    html_path = OUT_DIR / f"{stem}.html"
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    fig.write_html(html_path, include_plotlyjs="cdn")
    print(f"wrote HTML: {html_path}")
    for path in (png_path, pdf_path):
        try:
            fig.write_image(path, width=1400, height=800, scale=2)
            print(f"wrote {path.suffix.upper().lstrip('.')}: {path}")
        except Exception as exc:
            print(f"{path.suffix.upper().lstrip('.')} export failed: {type(exc).__name__}: {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the Kelmarsh power curve for all turbines over a year range"
    )
    parser.add_argument("--year-from", type=int, default=YEAR_FROM)
    parser.add_argument("--year-to", type=int, default=YEAR_TO)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    path = resolve_data_path()
    window, normal = load(path, args.year_from, args.year_to)
    print(f"normal {args.year_from}-{args.year_to} rows: {normal.height}")
    curve = fit_curve(normal)
    example_row(normal, curve)
    sample = scatter_sample(window)
    print(f"scatter rows: {sample.height}")
    curtailed_point = pick_curtailed_point(window)
    fig = build_figure(args.year_from, args.year_to, sample, curve, curtailed_point)
    write_figure(fig, args.year_from, args.year_to)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
