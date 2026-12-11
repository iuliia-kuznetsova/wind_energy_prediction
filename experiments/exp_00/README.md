# exp_00

Reference persistence forecast. No model is fitted, and this run is not a ladder step. Status `REFERENCE`. No parent.

## Definition

The row timestamp is the target. `power_actual` is SCADA `Power (kW)`.

`persistence_template` is the primary prediction. Inside one split, rows with non-null `power_actual` are sorted by `turbine_id` and `timestamp`. The prediction is unclipped `power_actual` shifted one row within the turbine. The first remaining row of each turbine is dropped. There is no `fill_nan` and no clip.

`persistence_strict` uses the previous row of the full series, scored only when that power is non-null and the gap is exactly 10 minutes. `persistence_clipped` uses those same rows and clips the origin to `[0, 2150]`.

## Split

Train through 2022 is not scored. Validation is 2023, all turbines. Test is 2024, turbine 2 (`EXCLUDE_TEST = (1, 3, 4, 5, 6)`). Seed 42. The forecast files hold the full grid: 315,360 validation rows and 52,704 test rows.

`state` comes from `data_preprocessing.assign_state` via `features_engineering_s1.run`. It does not use a stage-1 model.

## Results

`persistence_template` matched the reference.

| Variant | Split | Rows | MAE (kW) | RMSE (kW) | Bias (kW) |
| --- | --- | ---: | ---: | ---: | ---: |
| persistence_template | val | 314,302 | 94.2661 | 154.3999 | 0.0003 |
| persistence_strict | val | 314,240 | 94.255 | 154.372 | −0.0066 |
| persistence_clipped | val | 314,240 | 94.3191 | 154.3621 | 0.2344 |
| persistence_template | test | 52,603 | 98.3977 | 161.2507 | −0.0003 |
| persistence_strict | test | 52,598 | 98.3864 | 161.2282 | −0.0119 |
| persistence_clipped | test | 52,598 | 98.4066 | 161.2169 | 0.167 |

Validation `delivered_excluding_turbine_4`: 261,972 rows, MAE 97.073, RMSE 158.0421, bias 0.0016.

Stale template origins (lag over 10 minutes): 68 validation rows and 6 test rows. The other scored rows are exactly 10 minutes.

## Limits

The template origin skips null-power rows, so 68 validation rows and 6 test rows use an origin older than 10 minutes. `persistence_strict` leaves those rows unscored. Detailed slices, the weekly interval, and the ladder numbers use `persistence_template` only.

## Files

`src/main_exp_00.py`, `src/modelling_persistence.py`, `results/metrics.json`, `results/forecast_val.parquet`, `results/forecast_test.parquet`, `results/run_summary.md`, `results/exp01_comparison.md`. MLflow for this rerun is `mlflow_artifacts/mlflow.db`. The comparison with exp_01 is `tools/compare_exp00_to_exp01.py`.
