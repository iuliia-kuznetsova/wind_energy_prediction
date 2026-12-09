# NESO historic demand merge

Source files: `data/raw/demanddata_2016.csv` … `demanddata_2024.csv`.
Stage 2 source (not overwritten): `data/prep/features_stage2.parquet`.
Date strings in the CSVs are `01-JAN-2016` / `01-Jan-23`, parsed with `dayfirst=True`.

## Per-year load

Duplicate `(SETTLEMENT_DATE, SETTLEMENT_PERIOD)` rows removed: **0**.

| year | rows | date_min | date_max | period_min | period_max | ND nulls | embedded wind gen nulls |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2016 | 17568 | 2016-01-01 | 2016-12-31 | 1 | 50 | 0 | 0 |
| 2017 | 17520 | 2017-01-01 | 2017-12-31 | 1 | 50 | 0 | 0 |
| 2018 | 17520 | 2018-01-01 | 2018-12-31 | 1 | 50 | 0 | 0 |
| 2019 | 17520 | 2019-01-01 | 2019-12-31 | 1 | 50 | 0 | 0 |
| 2020 | 17568 | 2020-01-01 | 2020-12-31 | 1 | 50 | 0 | 0 |
| 2021 | 17520 | 2021-01-01 | 2021-12-31 | 1 | 50 | 0 | 0 |
| 2022 | 17520 | 2022-01-01 | 2022-12-31 | 1 | 50 | 0 | 0 |
| 2023 | 17520 | 2023-01-01 | 2023-12-31 | 1 | 50 | 0 | 0 |
| 2024 | 17568 | 2024-01-01 | 2024-12-31 | 1 | 50 | 0 | 0 |

2016–2018 omit `NSL_FLOW`, `ELECLINK_FLOW`, `VIKING_FLOW`, `GREENLINK_FLOW` (those links did not exist or were not published). 2023–2024 also have `SCOTTISH_TRANSFER`, which is **not** an interconnector in this merge and is not used.

## UTC conversion and clock changes

Method: local midnight `Europe/London` → UTC, then add `30 * (SETTLEMENT_PERIOD - 1)` minutes in UTC. Period timestamps are not localised.

`period_start_utc` strictly increasing: **True** (minimum step 0 days 00:30:00).

Clock-change days (46 in March, 50 in October):

| date | n_periods | month |
| --- | --- | --- |
| 2016-03-27 | 46 | 3 |
| 2016-10-30 | 50 | 10 |
| 2017-03-26 | 46 | 3 |
| 2017-10-29 | 50 | 10 |
| 2018-03-25 | 46 | 3 |
| 2018-10-28 | 50 | 10 |
| 2019-03-31 | 46 | 3 |
| 2019-10-27 | 50 | 10 |
| 2020-03-29 | 46 | 3 |
| 2020-10-25 | 50 | 10 |
| 2021-03-28 | 46 | 3 |
| 2021-10-31 | 50 | 10 |
| 2022-03-27 | 46 | 3 |
| 2022-10-30 | 50 | 10 |
| 2023-03-26 | 46 | 3 |
| 2023-10-29 | 50 | 10 |
| 2024-03-31 | 46 | 3 |
| 2024-10-27 | 50 | 10 |

Unexpected period counts (not 48, and not 46-in-March / 50-in-October): **0**

_none_

## Interconnector sign

Positive interconnector flow is treated as import to GB. Evidence: corr(system_demand_mw, IFA_FLOW) ≈ +0.14; corr(TSD − ND, IFA_FLOW) ≈ −0.60 (TSD includes export); evening-peak IFA is higher (more import) than overnight IFA. Raw IFA mean ≈ 923 MW. The `net_interconnector_flow_mw` column keeps this raw sign. No import/export flags are derived beyond this documented convention.

Embedded wind in these files is **embedded (distribution-connected) wind only**, not total GB wind. There is no `system_wind_generation_mw` column.

## Merge

- Forecast origin: `timestamp - 10 minutes`.
- `merge_asof(..., direction="backward", tolerance=2h)` on `forecast_origin_utc` vs `available_at_utc`.
- Forward-filled demand cells within turbine after the as-of merge: **0**.
- Duplicate `(timestamp, turbine_id)`: **0**.
- Rows with demand published after the origin: **0**.
- `system_demand_mw` range: 13367.0 … 51102.0 MW (mean 28423.1).
- `demand_percentile` range: 1.4259639516313027e-05 … 1.0.
- Percentiles fit on `available_at_utc` from **2018-01-01** through **2021-12-31** only (70128 demand values).
- Null `system_demand_mw` inside the demand file range: **0**.

## Coverage by stage 2 year

| year | row_count | demand_mean | demand_min | demand_max | null_pct |
| --- | --- | --- | --- | --- | --- |
| 2016 | 314496 | 31384.4 | 16396.0 | 51102.0 | 0.0 |
| 2017 | 315360 | 30373.2 | 16574.0 | 49883.0 | 0.0 |
| 2018 | 315360 | 30246.9 | 15841.0 | 49807.0 | 0.0 |
| 2019 | 315360 | 29357.5 | 15848.0 | 47081.0 | 0.0 |
| 2020 | 316224 | 27156.3 | 13367.0 | 45986.0 | 0.0 |
| 2021 | 315360 | 28345.8 | 16309.0 | 46433.0 | 0.0 |
| 2022 | 315360 | 26622.4 | 14879.0 | 46147.0 | 0.0 |
| 2023 | 315360 | 26051.7 | 13601.0 | 44109.0 | 0.0 |
| 2024 | 316224 | 26286.9 | 15071.0 | 45202.0 | 0.0 |

## Columns added to stage 2

- `system_demand_mw`
- `transmission_system_demand_mw`
- `england_wales_demand_mw`
- `embedded_wind_generation_mw`
- `embedded_wind_capacity_mw`
- `embedded_solar_generation_mw`
- `embedded_solar_capacity_mw`
- `residual_demand_mw`
- `embedded_wind_penetration`
- `embedded_wind_capacity_factor`
- `embedded_solar_capacity_factor`
- `non_bm_storage_mw`
- `pump_storage_pumping_mw`
- `net_interconnector_flow_mw`
- `demand_ramp_30m_mw`
- `demand_ramp_1h_mw`
- `demand_percentile`
- `residual_demand_percentile`

Metadata kept on the stage 2 file (not model features): `forecast_origin_utc`, `available_at_utc` (the NESO period end used for the join).

`period_start_utc` and `period_end_utc` are stored on the half-hourly table only.

## Are these features likely to help?

They capture **GB system stress** (demand level, residual demand after embedded wind/solar, demand ramps, interconnector balance) and therefore **curtailment / constraint pressure**, not Kelmarsh turbine physics. They may help stage 2 when the farm is held back by system actions that correlate with high embedded wind penetration or tight residual demand. They will not replace wind-speed or turbine-state features. Treat them as a hypothesis to test, not as a guaranteed MAE gain.
