# exp_00

Status: REFERENCE. No parent. No model. Primary prediction: persistence_template.

## Acceptance

persistence_template and non-null-target checks passed

## val

| Variant | Rows | MAE (kW) | RMSE (kW) | Bias (kW) |
| --- | ---: | ---: | ---: | ---: |
| persistence_template | 314302 | 94.2661 | 154.3999 | 0.0003 |
| persistence_strict | 314240 | 94.255 | 154.372 | -0.0066 |
| persistence_clipped | 314240 | 94.3191 | 154.3621 | 0.2344 |

Stale origin rows (lag over 10 min): 68. Lag exactly 10 min: 314234.

| Lag (min) | Rows |
| ---: | ---: |
| 20 | 14 |
| 30 | 9 |
| 40 | 2 |
| 50 | 2 |
| 60 | 8 |
| 70 | 1 |
| 90 | 7 |
| 100 | 7 |
| 130 | 6 |
| 190 | 2 |
| 370 | 2 |
| 380 | 2 |
| 390 | 1 |
| 500 | 1 |
| 940 | 1 |
| 1180 | 1 |
| 1430 | 1 |
| 1490 | 1 |

## test

| Variant | Rows | MAE (kW) | RMSE (kW) | Bias (kW) |
| --- | ---: | ---: | ---: | ---: |
| persistence_template | 52603 | 98.3977 | 161.2507 | -0.0003 |
| persistence_strict | 52598 | 98.3864 | 161.2282 | -0.0119 |
| persistence_clipped | 52598 | 98.4066 | 161.2169 | 0.167 |

Stale origin rows (lag over 10 min): 6. Lag exactly 10 min: 52597.

| Lag (min) | Rows |
| ---: | ---: |
| 20 | 1 |
| 40 | 1 |
| 130 | 1 |
| 260 | 1 |
| 300 | 1 |
| 310 | 1 |

## Validation delivered_excluding_turbine_4

Rows 261972, MAE 97.073, RMSE 158.0421, bias 0.0016.

Cleanup freed 760228681 bytes.

## Comparison with exp_01

# exp_00 compared with exp_01

exp_01 is read only. The template prediction is unclipped `power_actual` shifted one row
inside exp_01 rows with non-null `power_actual` and non-null model `power_pred`.
exp_00 `power_pred` is `persistence_template`.

## val

Rows only in exp_01: 0. Rows only in exp_00: 0.
Common rows: 314308. power_actual differs: 0.
Both persistence predictions present: 314302. Values differ: 0.
One persistence prediction is null: 0.

## test

Rows only in exp_01: 0. Rows only in exp_00: 0.
Common rows: 52604. power_actual differs: 0.
Both persistence predictions present: 52603. Values differ: 0.
One persistence prediction is null: 0.
