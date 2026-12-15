# Kelmarsh two-stage solution (exp_09)

This note describes the logic in `experiments/exp_09/src`. It is a two-stage forecast of delivered power: stage 1 estimates what the turbine could produce in unconstrained weather, stage 2 estimates a correction for operating state, and the product is the delivered forecast. A binary classifier supplies a probability that the interval is stopped or derated; that probability is an extra stage-2 feature. National-grid demand is not used. There is no gated blend and no residual calibrator.

The intended delivered prediction is:

`clip(available_power × availability_correction, 0, technical maximum)`

The correction is allowed to go above one, so it can undo stage-1 under-prediction. It is not physical availability above 100%. A reporting-only factor clipped to the unit interval is stored alongside it.

---

## Data merging

Raw Greenbyte SCADA CSVs are discovered for every turbine and year under `data/raw`. Each file’s header time zone is read, timestamps are parsed, and every timestamp is stored as UTC. For 2023 and 2024 the export repeats the year as cumulative blocks; only the first copy of each timestamp holds measurements, so later copies are dropped. Per-file parquet is cached, then all turbine-years are concatenated and sorted by turbine and timestamp.

Two published companions from the flag-and-onset deposit are joined on turbine and timestamp:

- the per-interval flag table
- the onset manifest (first valid time of each signal on each turbine)

Hub elevations from the farm static table are joined for air-density and air-pressure calculations. Status/event CSVs are loaded the same way as SCADA (zone-aware timestamps). Events with a positive duration are expanded onto the overlapping 10-minute bins and attached as binary flags (curtailment, alarm, stop, scheduled maintenance, forced outage). Instantaneous messages and intervals with end before start are not used as coverage.

Nothing is imputed. Rows stay in place even when a signal is cleared. The merged table is written only if hard checks pass: no remaining duplicate timestamps, row counts match the civil-year 10-minute grid, no non-null values before a signal’s onset, and almost every SCADA row matches the flag table.

---

## Data cleaning

Cleaning is signal-wise, not row-wise. A flagged reading is set to null; the interval remains so that stops and gaps stay visible.

- Flag-table rules null out-of-range wind, power, rotor speed, pitch, and selected voltage problems. Temperature is null only when the published temperature flag is on and the stored value is itself outside a plausible range.
- Each signal is null before that turbine’s first valid timestamp in the onset manifest.
- Wind-speed standard deviation and gust are null when they are physically implausible or wind speed itself is missing.
- Air density uses standard-atmosphere pressure at hub height and measured temperature; density is null outside a plausible temperature band. There is no barometer in the export.
- A wind-speed regime bit marks the published change from a two-sensor mean to a single sensor.

Operating state is assigned after a training-only median power curve is fit per turbine, regime, and wind-speed bin, using non-curtailed producing intervals. The curve is used only as a labelling device. Priority is: curtailed (from the event log), missing power or wind, stopped (producing wind band but power at or below zero), derated (producing wind band, expected curve high enough, and actual power far below that curve), otherwise normal. Normal includes idle-but-available intervals below cut-in or above cut-out.

---

## Data splitting

Splits are chronological and never random.

- **Train:** timestamps before the start of the validation year (all turbines, unless a turbine is excluded from train).
- **Validation:** the next calendar year, all turbines (the same turbine exclusions as train).
- **Test:** the last year, one held-out turbine; the others are dropped from test only.

Farm-level context (lags, farm means, the labelling curve) is computed on the full farm before those turbine filters, so a held-out test turbine still sees the other machines as they were.

**Stage 1** keeps only normal, unconstrained intervals: state is normal, no alarm, stop, curtailment, or maintenance flags, and power and wind speed are present and non-negative. That is the available-power sample. Rotor, pitch, nacelle direction and yaw are stored on the table but are not given to the available-power model, because they already encode stops and derating.

**Stage 2** keeps every timestamp. The correction target is built from stage-1 available power (out-of-fold on the training period). When available power is below a small fraction of rated power, the target is a low-wind guard (zero if actual power is not positive, one if it is). Otherwise it is actual power divided by available power, clipped to a finite upper bound. Rows with a null target are left out of the stage-2 fit but stay in the split files for scoring.

---

## Feature engineering

Features are origin-safe: rolling windows and lags look backward inside each turbine, and nothing is filled in.

**Stage 1 (weather → available power, same timestamp as the target).** Calendar in Europe/London: cyclic month and day-of-year, ISO week, hour, weekday, weekend, England bank holidays, and a solar-altitude daytime flag. Wind and nacelle angles are sines and cosines. Same-time weather includes wind speed, wind speed capped at rated wind, direction, temperature, density, pressure, turbulence intensity, and gust. History includes lagged wind and temperature, a short-term wind volatility, hourly mean and trend, a longer ramp, and six- and twenty-four-hour means. Weekly climatology is the mean wind speed for that turbine and ISO week using **earlier ISO years only**. The first ISO year therefore has no climatology.

**Stage 2 (operating state → correction).** Weather on the stage-2 row is the **previous** interval’s wind, direction, temperature, density, gust, rotor, pitch and yaw (the origin). Availability lags and rolling means/stds are shifted so they do not include the target interval. Other origin features: lagged state, time since last stop and last curtailment, recent stop counts, current stop duration, farm availability and power of the *other* turbines, farm wind, a rank of own availability among the farm, icing and high-wind flags, and lagged maintenance/curtailment flags. The classifier probability `p_stopped_or_derated_next` is attached after the classifier runs and is added to the stage-2 feature list. Current-row state, raw curtailment/stop flags, and actual power are not model features.

---

## Modelling

All CatBoost fits use the validation year for early stopping. Threads are pinned. A collapse check stops the pipeline if stage 1 no longer looks like a power curve at high wind, or if a chronological fold’s held-out predictions are essentially flat.

**Stage 1.** CatBoost RMSE on unconstrained actual power. In this experiment the fitted stage-1 artefacts are **reused from a cached earlier run** (same weather features and split) rather than retrained, then the current prediction cap is applied. When stage 1 is trained from scratch, training timestamps are cut into chronological folds: each fold’s model is fit on the other folds, and those out-of-fold predictions become available power on the training period. A final model is fit on all training rows and is used for validation and test. Predictions are clipped at zero and, if the cap is on, at the technical maximum. Actual power is never clipped as a training target.

**Binary classifier.** The label is whether the **target interval’s** assigned state is stopped or derated. A power-based backup label (persistent low power or persistent shortfall versus available power) is computed only to report agreement; it is not merged into the training target. The model is CatBoost log-loss with balanced class weights, using origin stage-2 features plus available power. Out-of-fold probabilities fill the training file; the model fit on all training rows scores validation and test. The decision threshold is chosen on validation by F1 (ties broken by recall). Test is not used to choose the threshold.

**Stage 2.** CatBoost RMSE on `availability_correction`, including the classifier probability. Null targets are dropped. There is no monotone constraint. Early stopping uses the validation split.

**Prediction.** Stage 1 produces available power on the stage-1 val/test rows. Stage 2 produces a correction on every stage-2 val/test row, clipped to the allowed ratio range. Delivered power is the product with the (OOF on train, final model otherwise) available-power series, then clipped to the technical maximum. The correction is not forced down to one before the multiply.

---

## Evaluation

Validation and test are scored separately. Test is reporting only; it is not used to pick thresholds or to stop training.

Stage 1 is scored as available-power error on the unconstrained stage-1 rows (overall, high wind, wind-speed bins, and normal production). Stage 2 is scored as error on the correction and on the reporting factor. Delivered power is scored as error between actual power and `available × predicted correction`.

A persistence baseline is the previous 10-minute actual power of the same turbine; skill is one minus the ratio of model MAE to that baseline. Slices include low power, stopped, derated, stopped-or-derated, normal production, power bands, turbine, and year. The share of intervals where actual power exceeds available power is recorded, as is the share of corrections above one.

Plots of residuals and of predicted versus actual correction are written next to the metrics files. Validation MAE is slightly optimistic: the same validation year is used for early stopping, classifier-threshold selection, and (in other experiments) a gated-blend grid.
