"""Wind-speed bins shared by residual calibration and evaluation."""

from __future__ import annotations

import polars as pl

from src.config import RESIDUAL_WS_EDGES, RESIDUAL_WS_LABELS


def ws_bin_expr(ws: pl.Expr) -> pl.Expr:
    expr = pl.when(ws < RESIDUAL_WS_EDGES[1]).then(pl.lit(RESIDUAL_WS_LABELS[0]))
    for edge, label in zip(RESIDUAL_WS_EDGES[2:], RESIDUAL_WS_LABELS[1:]):
        expr = expr.when(ws < edge).then(pl.lit(label))
    return expr.otherwise(pl.lit(RESIDUAL_WS_LABELS[-1]))


def season_expr(month: pl.Expr) -> pl.Expr:
    return (
        pl.when(month.is_in([12, 1, 2]))
        .then(pl.lit("DJF"))
        .when(month.is_in([3, 4, 5]))
        .then(pl.lit("MAM"))
        .when(month.is_in([6, 7, 8]))
        .then(pl.lit("JJA"))
        .otherwise(pl.lit("SON"))
    )
