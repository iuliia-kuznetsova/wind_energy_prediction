# Modelling plan (based on EDA of `data/raw`, 2016–2021)

Key EDA facts this plan relies on:
- SCADA is a complete 10-minute grid per turbine (6 × 315,360 rows); missing data appears as NaN, not as missing rows.
- 2016 is poor: `ws_std`, `ws1`, `ws2`, `vane` 100% missing, direction / temperature / pitch / rotor speed 35% missing. `ws_std`, `ws1`, `ws2`, `vane` are also 45–73% missing in 2017.
- Sensor errors: negative `ws2` (down to −15), `rotor_rpm` up to 50 (rated ≈ 15), pitch outside −5..95°.
- `gb_lost_curtailment_kwh` is always 0. `energy_kwh` ≈ power (0.98), `ws` ≈ `ws1` ≈ `ws2` (≈ 1.0).
- ~1.3% of rows are "stopped in good wind", ~0.2% are derated.
- Strong seasonality (winter ≈ 2× summer power), weak daily cycle.
- Farm power autocorrelation: 0.98 (10 min), 0.92 (1 h), 0.71 (6 h), 0.37 (24 h).
- Wind speed correlation between turbines 0.91–0.95. Turbine 6 produces less than others.

---

## 1. Business tasks

### Is the split into 3 tasks right?

Mostly yes, with one change to task 2.

| # | Task | Business value | Target |
| :-- | :-- | :-- | :-- |
| 1 (main) | Forecast power output of a turbine (or the farm) **h steps ahead** under normal operation | grid operator / energy trader needs to know how much energy will be delivered; planning of maintenance windows in low-wind periods | `power_actual(t + h)` |
| 2 | Forecast **wind conditions** (speed and direction) h steps ahead | wind is the driver of power; direction matters for yaw control and wake losses; a two-stage model (forecast wind → convert to power through the power curve) can be compared with the direct model of task 1 | `ws(t + h)`, and direction as `sin`/`cos` (or `u`, `v` wind components) at `t + h` |
| 3 | Anomaly detection (underperformance / upcoming failures) | find turbines that produce less than they should, detect faults early, reduce downtime | no target label: anomaly score = actual − expected power; labels from status events only for evaluation |

Why task 2 should be "wind speed + direction", not "wind power + wind direction": power is already task 1, so predicting it again would duplicate the work. Forecasting wind first and converting it to power is a standard alternative approach, and comparing the two is an interesting result.

### Important decisions to agree on

- **Horizon h** ("specific time interval"). Without weather forecasts (NWP) we only have the turbine's own history, and the autocorrelation drops to 0.37 at 24 h. Realistic horizons: **10 min, 1 h, 6 h**. Day-ahead would need weather forecasts as inputs. ERA5/MERRA2 are reanalysis (observed weather), not forecasts, so using their values at `t + h` would be a "perfect forecast" setting, not a realistic one.
- **Level**: one turbine, each turbine separately, or the whole farm (sum of 6 turbines). Farm level is the most relevant business case for grid / trading; turbine level is needed for anomaly detection.
- **"Normal operation" vs actual power** (task 1). Actual delivered power includes stops, which are not predictable from wind data. Predicting power under normal operation is a cleaner ML problem, but we must say clearly that the test score is measured on normal-operation periods only.

---

## 2. Common data preparation (all tasks)

### 2.1 Cleaning
1. Drop `gb_lost_curtailment_kwh` (always 0).
2. Replace physically impossible values with NaN (thresholds from turbine specs, not from IQR):
   - `ws`, `ws1`, `ws2` < 0 or > 40 m/s;
   - `rotor_rpm` > 17;
   - `pitch` outside −5..95°;
   - `wind_dir`, `nacelle_pos` outside 0..360.
3. Slightly negative power (own consumption, down to −21 kW) is valid. For the target of task 1 it can be clipped to 0; values slightly above rated (up to 2,087 kW) can be kept or clipped to 2,050.
4. Fix / drop the status event with `end < start`. Events without `end` are instantaneous messages, treat their duration as 0.
5. **2016**: drop it, or use it only for models that need just `ws` and `power_actual` (these are mostly available). Recommended: start from 2017.
6. `ws1`, `ws2`: drop (copies of `ws`, mostly missing in 2016–2017).

### 2.2 Merging SCADA with status events
Yes, they should be merged. Status is event-based (`start`, `end`), SCADA is 10-minute based, so we need an **interval join**: for every turbine and every 10-minute row, find the events that overlap `[timestamp, timestamp + 10 min)`. Useful columns after the join:
- `is_stop` (a Stop event overlaps the interval), `is_warning`;
- `iec_category` of the overlapping event (e.g. Forced outage, Scheduled Maintenance, Full Performance);
- `minutes_since_last_stop`, `stops_last_24h` (for features, only from the past).

Uses:
- define the **normal operation** flag (task 1 target filter, task 3 training data);
- labels for evaluating anomaly detection (task 3).

Normal operation = no overlapping Stop event **and** `iec_category` is Full Performance (or empty) **and** `gb_lost_downtime_kwh == 0` **and** the point is not far below the power curve (e.g. not "ws > 5 and power ≤ 0", not derated).

Note: `gb_lost_*` columns are calculated afterwards by Greenbyte. Use them **only** for filtering and labelling, never as model features.

### 2.3 Should turbines be merged into one dataset?
Merging itself does not cause leakage. **How we split and which features we use** can.

- **Long format** (rows = turbine × timestamp, `turbine` as a categorical feature) is fine and gives 6× more training data. Split **by time** with the same cut-off date for all turbines.
- **Leakage case 1**: random split, or split by turbine (train on turbines 1–5, test on turbine 6 in the same period). Wind at all turbines is 0.91–0.95 correlated, so the test turbine's weather is already "seen" in training.
- **Leakage case 2**: using other turbines' values **at the same timestamp `t`** to forecast turbine k at `t`. In real forecasting these are not known yet. Other turbines' values **up to the issue time** are allowed and useful.
- For anomaly detection (task 3) the same-time values of neighbour turbines are allowed (it is not forecasting), and they are very useful: "turbine 3 produces less than its neighbours under the same wind".
- **Wide format** (one row per timestamp, columns for each turbine) is natural for farm-level forecasting.

### 2.4 Leakage and the "t−2" question
The rule is not "always t−2". The rule is: **to forecast `t + h` made at issue time `t`, use only data up to `t`**. Equivalently, to predict the value at time `T` with horizon h, features may use data up to `T − h`.

- 10-minute-ahead forecast of `T` → data up to `T − 1` (one step before).
- 1-hour-ahead → data up to `T − 6`.
- 6-hour-ahead → data up to `T − 36`.
- "Up to `T − 2`" is right for a 20-minute horizon, or if we assume a 10-minute delay before data reaches the model (data latency).

Other places where leakage hides:
- **Rolling / lag features**: build them with `.shift(h)` so that the window ends at issue time.
- **Imputation**: linear interpolation uses the next known value, i.e. the future. Use forward fill, or interpolate only gaps that ended before the issue time.
- **Scaling, power-curve fitting, outlier thresholds, target encoding**: fit only on the training set.
- **Same-time variables**: `energy_kwh(t)`, `rotor_rpm(t)`, `pitch(t)`, `is_stop(t)` almost reveal `power_actual(t)`. Never use them for the target timestamp, only their past values.
- **Normal-operation filter** uses future information (we know afterwards that the turbine worked normally). This is acceptable because the task is defined as "power under normal operation", but it must be stated in the results.

### 2.5 Train / validation / test split
Always split **by time**, never randomly:

| Set | Period | Purpose |
| :-- | :-- | :-- |
| train | 2017-01-01 – 2019-12-31 | fit models |
| validation | 2020 | tune hyperparameters, choose features, set anomaly thresholds |
| test | 2021 | final, one-time evaluation |

- Each set covers full years, so all seasons are represented.
- Leave a **gap** between sets at least as long as the longest look-back window plus the horizon, so windows don't cross the boundary.
- For tuning inside the training period use **walk-forward (expanding window) cross-validation** (`TimeSeriesSplit` with `gap`).
- After final model selection, retrain on train + validation and evaluate once on test.

---

## 3. Task 1 (main): power forecasting under normal operation

### Preprocessing
- **Target** `power_actual(t + h)`: drop rows where the target is missing or not in normal operation. Never impute the target.
- **Features with missing values**:
  - gaps ≤ 1 hour: forward fill (causal);
  - longer gaps: fill wind speed from neighbour turbines (lagged), otherwise drop the windows that contain them;
  - add a "was missing" indicator;
  - LightGBM / XGBoost / CatBoost handle NaN natively; linear models and NNs need imputed data.
- **Outliers**: physically impossible values → NaN (section 2.1); power curve outliers excluded from the target via the normal-operation filter. Don't use the IQR rule (it marks 17% of pitch values, mostly normal stops).
- **Scaling** (linear models, NN): `StandardScaler` / `MinMaxScaler` fitted on train only.

### Feature engineering
All features computed from data up to issue time `t`.
- **Lags** of `power_actual`, `ws`, `ws_std`, `rotor_rpm`, `pitch`: `t, t−1, …, t−k` (e.g. last 1–6 hours).
- **Rolling statistics** over 30 min / 1 h / 3 h / 6 h: mean, std, min, max, last − mean (trend), number of missing values.
- **Ramp features**: differences `ws(t) − ws(t−1)`, `power(t) − power(t−6)`.
- **Physics**:
  - `ws³` (power ∝ v³ below rated);
  - **power-curve power**: empirical power curve fitted on train (median power per 0.5 m/s bin), applied to recent `ws`;
  - air density proxy from temperature (ρ ∝ 1/T in Kelvin).
- **Direction**: `sin`/`cos` of `wind_dir`, `nacelle_pos`, `vane`, and wind components `u = ws·sin(dir)`, `v = ws·cos(dir)`. Direction also captures wake effects (turbine 6!).
- **Calendar**: `sin`/`cos` of hour of day and day of year, month.
- **Turbine**: `turbine` as a categorical feature (long format); lagged wind speed / power of neighbour turbines and the farm mean.
- **Availability history**: minutes since last stop, number of stops in the last 24 h.
- **Forecasting strategy**: one model per horizon (direct strategy) is simpler and usually better than one model with horizon as a feature.

### Modelling
Target: `power_actual(t + h)` per turbine, or the farm sum. Clip predictions to [0, 2,050] kW per turbine.

| Family | Models | Notes |
| :-- | :-- | :-- |
| Baseline | persistence `ŷ(t+h) = y(t)`; climatology (mean by month × hour); power curve applied to persisted wind speed | persistence is very strong for short horizons; every model must beat it |
| Linear / econometrics | Ridge / Lasso on lag features; ARIMA / SARIMAX with wind speed as exogenous input | interpretable; SARIMAX is slow on 300k rows, fit on hourly data or a shorter period |
| Random forest | `RandomForestRegressor` | robust, little tuning; cannot extrapolate (fine, power is bounded) |
| Gradient boosting | LightGBM, XGBoost, CatBoost | expected best on tabular lag features; handles NaN; use early stopping on validation |
| Neural networks | MLP on lag features; LSTM / GRU / 1D-CNN on a look-back window (e.g. last 6–24 h) | needs scaling and imputed data; compare with GBM fairly (same inputs, same split) |

### Metrics
- **MAE** and **RMSE** in kW.
- **nMAE / nRMSE** = error / rated power (2,050 kW per turbine, 12,300 kW for the farm), in %. This is the industry standard and makes turbine and farm results comparable.
- **Skill score** vs persistence: `1 − RMSE_model / RMSE_persistence` (> 0 means better than persistence).
- **Bias** (mean error): systematic over / under-forecasting.
- Don't use MAPE: power is often close to 0, so percentage errors explode.
- Report all metrics **per horizon**.

---

## 4. Task 2: wind speed and direction forecasting

### Preprocessing
- Same cleaning, split and leakage rules as task 1.
- Normal-operation filter is **not** needed for wind speed (wind exists even when the turbine stops), but the nacelle anemometer is less reliable while the turbine is stopped or yawing. Keep these rows and add an `is_stop` flag from the past as a feature.
- Direction: work with `u`, `v` or `sin`/`cos`, never the raw angle (359° and 1° are neighbours).
- `wind_dir` and `nacelle_pos` are 0.89 correlated; `wind_dir` is the better target.

### Feature engineering
- Lags and rolling statistics of `ws`, `ws_std`, `u`, `v`, `sin`/`cos(dir)`.
- Neighbour turbines' lagged wind speed and direction (wind arrives at upwind turbines first, so the "upwind" turbine depends on direction).
- Calendar features, temperature (lagged).

### Modelling
- **Targets**: `ws(t + h)` (regression); `sin(dir(t + h))` and `cos(dir(t + h))`, or `u(t + h)` and `v(t + h)`, then convert back to angle with `atan2`.
- Same model families as task 1; the econometric option here is **VAR** (vector autoregression) on `ws`, `u`, `v` together.
- Multi-output models: separate models per target, or one NN with several outputs.
- **Two-stage power forecast**: forecasted `ws(t + h)` → empirical power curve → power. Compare with the direct models of task 1.

### Metrics
- Wind speed: MAE, RMSE (m/s), skill vs persistence.
- Direction: **circular** mean absolute error, `|((ŷ − y + 180) mod 360) − 180|` in degrees; skill vs persistence.
- Two-stage power: the task 1 metrics.

---

## 5. Task 3: anomaly detection

Use the raw data here, not the pre-cleaned dataset: the cleaning removed many of the abnormal points we are trying to find.

### Approach A: normal behaviour model (recommended)
1. Train a regression model of **expected power at time t** from same-time wind conditions: `ws(t)`, `ws_std(t)`, direction `sin`/`cos`, `temp_c(t)`, turbine, neighbours' power and wind at time t.
   - This is not forecasting, so same-time inputs are allowed.
   - Don't use `pitch`, `rotor_rpm`, `energy_kwh` as inputs: they are control signals that already reflect the turbine state, so the model would "explain away" the anomaly.
2. Train **only on normal-operation rows** of the training period.
3. **Residual** = actual − expected power. Smooth it (rolling mean over e.g. 6 h / 1 day) to reduce noise.
4. **Threshold**: from the residual distribution on normal-operation validation data (e.g. below the 1st percentile or −3σ for a sustained period).

### Approach B: unsupervised / reconstruction
- Isolation Forest or an autoencoder (NN) on SCADA features; reconstruction error = anomaly score.

### Approach C: supervised failure prediction
- Target: "a Forced outage Stop starts within the next N hours" (binary), from the status events.
- Strong class imbalance; this is a forecasting task, so the leakage rules of section 2.4 apply.

### Preprocessing specific to task 3
- **Do not remove** outliers that are real behaviour (stops, derating): they are what we detect. Remove only impossible sensor values.
- Separate the event types: Forced outage, Scheduled Maintenance and Requested Shutdown are different kinds of "anomalies". Planned stops should not count as detections we want.
- Same time-based split. Labels exist only from status events, so they are used for **evaluation and threshold tuning**, not for training (A and B).

### Metrics
- Normal behaviour model quality: MAE / RMSE on normal-operation test data (lower = tighter baseline).
- Detection (against Stop events with `iec_category` = Forced outage, at event level): precision, recall, F1, PR-AUC.
  - Don't use accuracy: anomalies are rare.
- **Detection lead time**: how many hours before a Forced outage the score crosses the threshold.
- False alarms per turbine per month (what maintenance staff actually care about).

---

## 6. Evaluation and error analysis (all tasks)

### Comparing models
- Same test period (2021), same horizons, same rows (normal operation filter applied in the same way), same inputs available.
- One summary table: model × horizon × metric, plus training time.
- Skill score vs persistence, to show the improvement over the simplest model.
- Statistical significance of the difference between two models: **Diebold–Mariano test** on the error series (econometrics).
- Stability: walk-forward results for each validation fold (mean ± std), not one number.

### Exploring errors
- **Residuals vs predicted** and **predicted vs actual** scatter plots.
- **Error by wind speed bin**: errors should be largest on the steep part of the power curve (≈ 4–12 m/s) and near cut-in / cut-out.
- **Error by time**: by month / season, hour of day, year.
- **Error by turbine**: does the model handle turbine 6 worse?
- **Error by wind direction sector** (wakes).
- **Ramp events**: errors when power changes quickly (e.g. > 30% of rated within 1 h). These matter most for grid operators.
- **Residual autocorrelation**: if residuals are autocorrelated, some time structure is still not captured (add lags / features).
- **Worst cases**: plot actual vs predicted time series around the largest errors and check the status events at that time.
- **Feature importance**: built-in importance and SHAP values for GBM / RF; coefficients for linear models.
- Anomaly detection: inspect every false positive / false negative on a timeline together with the status messages.

---

## 7. Suggested order of work
1. Data cleaning + interval join of status events + normal-operation flag (shared by all tasks).
2. Task 1 for one horizon (1 h), turbine level: persistence → Ridge → RF → LightGBM → LSTM.
3. Extend to other horizons and to farm level.
4. Task 2 and two-stage comparison.
5. Task 3 (normal behaviour model on top of the task 1 feature pipeline).

---
# Two-stage modelling of actual power production

## Targets
The target of stage 1 is available power.

Operationally, you observe it as power_actual on rows where the turbine is normal and unconstrained. On those rows o stage 1 data, actual power equals available power, because nothing is limiting output. That is why the training target column is power_actual restricted to clean rows — but the quantity being learned is the physical ceiling, not the delivered power in general.

So the distinction is:

Concept	Role
Available power	The true stage 1 target
power_actual on normal, unconstrained rows	The observable proxy used to train it
power_available	The stage 1 model's prediction, used as the stage 2 denominator
Why this matters
If stage 1 were genuinely targeting actual power across all rows, it would have to learn outages and curtailment, and stage 2 would have nothing left to explain. By restricting training to clean rows, you ensure the target is the unconstrained ceiling.

At inference, stage 1 produces power_available for every timestamp, including rows where the turbine was curtailed or stopped. That prediction is the counterfactual "what this turbine could have produced given the wind."

Corrected one-line summary
Stage 1 predicts available power, trained on actual power during normal, unconstrained operation. Stage 2 predicts the availability factor, the ratio of actual to available power.

The formula
𝑎
𝑡
=
𝑃
actual
,
𝑡
𝑃
avail
,
𝑡
a 
t
​
 = 
P 
avail,t
​
 
P 
actual,t
​
 
​
 
Numerator: power_actual — read directly from the SCADA data.

Denominator: power_available — the stage 1 model's prediction for the same timestamp.

Stage 2 then learns to predict 
𝑎
𝑡
a 
t
​
  from features available at forecast time. It does not produce the denominator; it produces the ratio.

Training stage 2 without leakage
There is a subtlety. If you compute power_available using a stage 1 model that was trained on the same rows, those predictions are too accurate. Stage 2 then sees an artificially clean denominator and learns the wrong relationship.

Use out-of-fold predictions instead:

Split the training period into folds.

Train stage 1 on all folds except one, predict the held-out fold.

Repeat until every training row has a prediction from a model that did not see it.

Compute availability_factor from those out-of-fold predictions.

Train stage 2 on that.

For validation and test, use the stage 1 model trained on the full training period. This keeps stage 2 honest and stops it from compensating for stage 1's in-sample fit.

At inference time
You will not have actual power for the future. The chain is:

Stage 1 predicts power_available at 
𝑡
+
1
t+1.

Stage 2 predicts availability_factor at 
𝑡
+
1
t+1.

Multiply: 
𝑃
^
actual
,
𝑡
+
1
=
𝑃
^
avail
,
𝑡
+
1
×
𝑎
^
𝑡
+
1
P
^
  
actual,t+1
​
 = 
P
^
  
avail,t+1
​
 × 
a
^
  
t+1
​
 .

Actual power is only needed to build the target during training. It is never an input at prediction time.

## Data
stage 1
Stage 1 should contain rows that are normal and unconstrained, which means that you need to nclude in stage 1 data only timestaps where:
- Status is normal,
- No active alarm or maintenance flag.
- No curtailment or grid constraint.,
- No derating, 
- power_actual is not negative and not a sentinel value,
- no curtailment signal.

Also exclude rows where wind_speed is missing, negative, or a sentinel. A physical model cannot learn from placeholder values.

Stage 1 feature set:
- timestamp  - should be UTC
- turbine_id - should be categorical
- power_actual - kW, normal and unconstrained only
- month_sin, 
- month_cos
- week - should be ISO, otherwise week 1 can split across years incorrectly.
- day_of_year_sin, 
- day_of_year_cos
- wind_speed
- wind_direction_sin, 
- wind_direction_cos
- air_temperature
- air_temperature_lag144
- air_pressure - if exists or possible to add
- air_density - if exists or possible to add
- humidity or dewpoint - if exists or possible to add
- air_turbulance - standard deviation of wind speed divided by mean wind speed over the same window, a true turbulence intensity.
- wind_gust - if exists or possible to add
- wind_shear - only if multiple heights exist
- ws_week_clim - computed before year exclusion
- rotor_speed - if available
- pitch_angle - if available
- nacelle_direction_sin - if available
- nacelle_direction_cos - if available
- yaw_error - if available, same angle convention as wind direction
- ws_lag1, 
- ws_lag2, 
- ws_lag3, 
- ws_lag6, 
- ws_lag144
- wd_changed_1d - binary, 1 if the circular difference in wind direction between t and t-144 exceeds a set angle of 30°
- ws_vol_30m - standard deviation of 10-minute wind-speed changes over 30 minutes, realised volatility
- ws_mean_1h
- ws_trend_1h
- ws_ramp_3h
- ws_mean_6h
- ws_mean_24h

Remove entirely from stage 1 data:
- power_week_clim
- capacity_factor
- all power lags and power rolling windows
- all event, status, alarm, maintenance, and curtailment columns
- current, voltage, reactive power, energy counters

Stage 2
Should include all timestraps.

Stage 2 feature set (keep the order):
- timestamp - should be UTC
- turbine_id - should be categorical
- power_actual - power from data
- power_available - prediction of power from stage 1, leave it empty right now
- availability_factor - target of stage 2, calculated as power_actual devided to power_available​, clipped to 0
- month, 
- week, 
- hour, 
- day_of_week
- is_weekend
- is_holiday
- is_daytime
- wind_speed
- wind_direction_sin
- wind_direction_cos
- air_temperature
- air_density
- wind_gust
- wind_speed_std_30m
- rotor_speed, pitch_angle
- yaw_error
- humidity
- availability_lag1
- availability_lag6
- availability_lag144
- availability_roll_6h_mean
- availability_roll_6h_std
- availability_roll_24h_mean
- availability_roll_24h_std
- state_label_lag1
- farm_availability_others
- farm_power_others_total - sum only the other turbines
- turbine_availability_rank_lag1 - leaks if it is computed at the target timestamp, so should be lagged
- farm_wind_speed_mean
- farm_wind_direction_sin
- farm_wind_direction_cos
- wind_speed_forecast_t1 - if can be found or lagged wind speed
- wind_speed_ramp_1h
- temperature_min_6h
- icing_risk_flag
- high_wind_flag
- maintenance_flag - if there is info of planned only mainteinance
- constraint_flag - if known at issue time
- days_since_last_stop
- recent_stop_count_24h
- time_since_last_curtailment
- system_demand - if can be found and added
- system_wind_generation - if can be found and added
- demand_percentile - if can be found and added

Should be excluded from stage 2 data:
- power_actual- only used for calculations of availability factor, should be excluded before training
- power_available - only used for calculations of availability factor, should be excluded before training
- state_label 
- raw event codes, alarm counts, stop codes
- any column derived from the event log after labelling
- farm totals that include the target turbine
- availability rank computed at t+1

Every feature must be defined relative to the forecast origin t, predicting the target at t+1. The following need explicit lagging:
- availability_lag1 should be availability at t, not at t+1
- availability_roll_6h_mean, availability_roll_6h_std, and the 24-hour versions must end at t, shifted by one step.
- temperature_min_6h must cover the six hours ending at t, not include t+1
- wind_speed_ramp_1h must be the change ending at t
- high_wind_flag and icing_risk_flag must use forecast or lagged weather, never realised weather at t+1
- days_since_last_stop and recent_stop_count_24h must be computed through t only
- system_demand, system_wind_generation, and demand_percentile must use the latest published values at the forecast issue time. Elexon data has a publication lag, so using the value stamped t+1 is future information .
- demand_percentile must be fitted on the training period only, not the full dataset.

Target construction problems
The ratio 
𝑃
actual
/
𝑃
avail
P 
actual
​
 /P 
avail
​
  is unstable when the denominator is small. At low wind, stage 1 may predict near zero, and dividing by it produces wild values. Guard the target:
Compute the factor only when power_available exceeds a threshold, for example 5% of rated capacity.
Below that threshold, set the factor to 1 for normal rows and 0 for stopped rows.
Clip to as planned, but log how often clipping occurs. Frequent clipping at 1 means stage 1 is under-predicting, not that availability is perfect.
Also decide how you treat power_actual > power_available. Clipping to 1 hides stage-one error. That is acceptable for a ratio target, but it should be monitored separately.

## Logging to mlflow
How to open the MLflow page
From the project root, with the same venv:


.\.venv_wind_energy\Scripts\python.exe -m mlflow ui --backend-store-uri "sqlite:///C:/Users/iulii/Documents/Pet Projects/wind_energy_prediction/wind_energy_prediction/mlflow.db"
Use forward slashes in the URI on Windows. Keep the terminal open; the UI usually serves at:

http://127.0.0.1:5000

Open that in a browser → experiment kelmarsh_wind → click a pipeline run → nested stage1 / stage2, metrics, and artifacts (model + JSON reports).

If the DB path is wrong, MLflow starts with an empty store. The URI must match what mlflow_tracking.py uses (sqlite:/// + absolute path to mlflow.db).

Shorter alternative from project root (often works):


.\.venv_wind_energy\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db
(run with cwd = project root)

Quick mental model
Action	Command
Log runs
python -m src.main (with modelling/eval not all skipped)
View runs
python -m mlflow ui --backend-store-uri ... then http://127.0.0.1:5000
Files on disk
mlflow.db, mlflow_artifacts/ (both in .gitignore)
You will see a new pipeline run per full training/eval execution; compare runs in the UI via params and the flattened val_* / test_* metrics.

### Original data
Data comes from the Kelmarsh wind farm in Northamptonshire, UK (12.3 MW in total), and covers six Senvion MM92 turbines of the same type (2.05 MW each). 
It was released by Cubico Sustainable Investments under the CC-BY-4.0 license, so we have to cite it in our results:
Plumley, C., & Takeuchi, R. (2025). Kelmarsh wind farm data [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.16807551

The core contents are:
- 10-minute SCADA time series, grouped by year from 2016 to the end of 2024 (earlier versions of the dataset end in mid-2021).
- Events/alarms data — roughly 3,000–6,000 events per turbine, capturing alarms and operational changes such as wind dropping below minimum operating speed.
- Static metadata — turbine coordinates, rated power, rotor diameter, hub height, plus a KMZ file for visualization in Google Earth.
- Supporting meter data — site substation/PMU and fiscal/grid meter readings where available.

Each turbine has around 298 time-series signals, including wind speed, power output, rotor speed, temperature, and other operational parameters. Not all signals are available across the entire period.

### Prepared data
The modelling tables in `data/prep` are built by `src/main.py`. Preprocessing merges every year. Stage 1 features are engineered on that full series, then stage 1 is split and modelled. The stage 1 prediction is available power. Stage 2 features use that prediction as the availability-factor denominator, and stage 2 is then split and modelled. Prediction and evaluation run on validation and test. By default the removed years are 2016 and 2017. The local export currently contains 2018–2024, so that default removes no rows until the earlier years are added.

```bash
.venv_wind_energy\Scripts\python.exe -u -m src.main
```

Pass `--exclude-years ""` to keep every year, or `--exclude-years 2016` to drop only 2016. Turbine 4 is left out of training and validation. The test files keep turbine 2 only. Change that with `--exclude-train` and `--exclude-test`.

## How the datasets are built

### 1. Merge and clean (`src/data_preprocessing.py`)

The script reads every `Turbine_Data_Kelmarsh_*.csv` under `data/raw`. It does not drop a year.

1. The Greenbyte header is nine comment lines. The real header starts with `# Date and time`, so those nine lines are skipped. Timestamps are parsed as UTC. Files that declare another zone are converted to UTC.
2. The 2023 and 2024 files repeat the year in 81 cumulative blocks. Only the first copy of each timestamp has measurements. Duplicates are removed with keep-first, which is the reconstruction published with the flag table (Zenodo 10.5281/zenodo.23171808).
3. Rows are sorted by turbine and timestamp and concatenated. A full non-leap year has 52,560 intervals of 10 minutes. A leap year has 52,704.
4. The flag table nulls a cell that is a sentinel, out of range, or a voltage-scale artefact. The row stays. Dropping it would erase stops that stage 2 still needs. The 2023–2024 reconstruction flag is informational and does not null values.
5. Each signal is set to null before the onset time in `onset_manifest.csv`. Those gaps are structural and are not imputed.
6. `power_actual` is the measured `Power (kW)` after that nulling. It is not clipped here.
7. Air pressure is the standard-atmosphere pressure at the turbine's hub elevation, in hPa. The export has no barometer. Air density is that pressure divided by `287.058 * temperature in kelvin`, and only while temperature is between −40 °C and 60 °C.
8. `ws_regime` is 0 before 2018-04-11 00:00 UTC and 1 afterwards. Up to 10 April 2018 the primary wind speed is the mean of the two nacelle sensors. After that it follows one sensor. The two periods are not pooled unmarked.
9. Status events with a positive duration are joined onto the 10-minute grid. A bin is marked when it overlaps the event. The marks are `is_curtailment` (status Curtailment), `is_alarm` (status Warning), `is_stop` (status Stop), `maint_scheduled` (stop with IEC category Scheduled Maintenance) and `maint_forced` (stop with IEC category Forced outage). Instantaneous events, whose end is `-`, are not expanded.
10. The merged file is `data/prep/scada_merged.parquet`, together with the onset manifest, the flag table and `preprocessing_report.json`. Voltage, current, reactive power and energy counters are not kept.

Wind-speed standard deviation and maximum, nacelle position, rotor speed and blade pitch are kept because later features use them. Humidity, dew point and a second anemometer height are not in the export.

### 2. Stage 1 features (`src/features_engineering_stage1.py`)

Features are calculated on the merged series, for every turbine and year. The result is `data/prep/features.parquet`. A lag at the first interval of a later year can therefore use the previous year when that year is in the raw data. This step does not write the stage files.

Calendar fields use Europe/London. `week` is the ISO week, so week 1 is not split across the calendar-year boundary. Day-of-year sine and cosine use the length of that local year, including leap years. Month sine and cosine use the twelve months. `is_daytime` is civil daylight at Kelmarsh (52.40°N, 0.95°W) from solar elevation. `is_holiday` uses England bank holidays for 2016–2024. `is_weekend` is Saturday or Sunday.

`ws_week_clim` is the mean wind speed for that turbine and ISO week, pooled from earlier ISO years only. The earliest ISO year is null. No power climatology is stored.

Wind-direction sine and cosine, nacelle-direction sine and cosine, and yaw error use the same 0–360° convention. Yaw error is the signed circular difference `wind direction − nacelle position`, in the range −180° to 180°. `wd_changed_1d` is 1 when the circular difference between the current direction and the direction 144 steps earlier is at least 30°.

`air_turbulence` is the 10-minute wind-speed standard deviation divided by the 10-minute mean. It is null when the mean is below 0.5 m/s. `wind_gust` is the 10-minute maximum wind speed. Wind shear is not computed: each turbine has one hub height.

Same-time wind history, used by stage 1, is built inside each turbine on the regular 10-minute grid:

| Column | Window | Meaning |
|---|---|---|
| `ws_lag1`, `ws_lag2`, `ws_lag3`, `ws_lag6` | 1, 2, 3, 6 steps | Wind speed 10, 20, 30 and 60 minutes earlier |
| `ws_lag144`, `air_temperature_lag144` | 144 steps | Value 24 hours earlier |
| `ws_vol_30m` | 3 steps | Standard deviation of the 10-minute wind-speed changes |
| `ws_mean_1h`, `ws_trend_1h` | 6 steps | Mean, and least-squares slope in m/s per hour |
| `ws_ramp_3h` | 18 steps | Current wind speed minus the value 3 hours earlier |
| `ws_mean_6h` | 36 steps | Half-day mean. At least 18 values are required |
| `ws_mean_24h` | 144 steps | Daily mean. At least 72 values are required |

A median power curve, in 0.5 m/s bins for each turbine and wind-speed regime, is fit only to label derated intervals. The fit uses rows that remain after year exclusion and that fall before 2023-01-01. It ignores curtailment, non-positive power, and wind outside 3–24 m/s. Bins with fewer than 30 points are dropped. That curve is not `power_available`. Available power is the stage 1 model's prediction, written later to `data/prep/power_available.parquet`.

Operating state, in priority order, is curtailed, unlabelled when power or wind is missing, stopped when wind is between cut-in and cut-out and power is at or below zero, derated when power is below half the curve and at least 300 kW short while the curve expects at least 400 kW, otherwise normal. Normal therefore includes low-wind idle and shutdowns above cut-out.

### 3. Stage 1 split and model

`src/data_splitting_stage1.py` removes the selected years, keeps the normal unconstrained rows, and cuts them into train through 2022, validation 2023 and test 2024. Turbines excluded from training are also excluded from validation.

`src/modelling_stage1.py` fits a LightGBM regressor on the stage 1 training rows. The model uses the weather and calendar columns. Rotor speed, pitch, nacelle direction and yaw error stay in the table, and they are not model inputs, because they already show whether the turbine is producing. Training-period predictions are out of fold by calendar year. Validation, test, and every non-training row use the model fit on the full stage 1 training set. Those predictions are `power_available` on every interval.

### 4. Stage 1

Stage 1 learns power from the wind at the same timestamp. A row is kept only when all of the following hold:

- state is normal, so the row is not curtailed, stopped, derated, or missing power or wind
- no warning, stop, planned-maintenance, forced-outage, or curtailment event overlaps the interval
- `power_actual` is present and not negative (flag-table sentinels are already null)
- wind speed is present and not negative

The written columns, in order, are `timestamp` (UTC), `turbine_id` (categorical), `power_actual`, `month_sin`, `month_cos`, `week`, `day_of_year_sin`, `day_of_year_cos`, `wind_speed`, `wind_direction_sin`, `wind_direction_cos`, `air_temperature`, `air_temperature_lag144`, `air_pressure`, `air_density`, `air_turbulence`, `wind_gust`, `ws_week_clim`, `rotor_speed`, `pitch_angle`, `nacelle_direction_sin`, `nacelle_direction_cos`, `yaw_error`, `ws_lag1`, `ws_lag2`, `ws_lag3`, `ws_lag6`, `ws_lag144`, `wd_changed_1d`, `ws_vol_30m`, `ws_mean_1h`, `ws_trend_1h`, `ws_ramp_3h`, `ws_mean_6h`, `ws_mean_24h`.

These are not in stage 1: `power_week_clim`, capacity factor, power lags, power rolling windows, event and alarm columns, and electrical counters. Humidity and wind shear are absent from the source data.

### 5. Stage 2

`src/features_engineering_stage2.py` reads `features.parquet`, joins `power_available`, and builds the availability factor and its lags. `src/data_splitting_stage2.py` then applies the same year, time and turbine cuts as stage 1. `src/modelling_stage2.py` fits a LightGBM regressor to the factor. Prediction multiplies the two model outputs. Evaluation writes `results/evaluation.json`.

Stage 2 keeps every remaining 10-minute interval. The timestamp is the interval being predicted, called t+1. Features are known at the previous interval, the forecast origin t. Calendar fields are the calendar of t+1, which is known ahead. In particular:

- `availability_lag1` is the availability factor at t. `availability_lag6` and `availability_lag144` are the factor 1 hour and 24 hours before t+1.
- The 6-hour and 24-hour availability-factor mean and standard deviation end at t.
- `state_label_lag1` is the operating state at t. The state at t+1 is not stored.
- Farm availability, farm power, farm wind speed and farm wind direction use the other turbines only, at time t. The target turbine is subtracted out.
- `turbine_availability_rank_lag1` is the turbine's rank of the availability factor at t.
- `wind_speed`, direction, temperature, density, gust, rotor speed, pitch and yaw error are the values at t.
- `wind_speed_std_30m` is the standard deviation of wind speed over the 30 minutes ending at t.
- `wind_speed_ramp_1h` is the wind-speed change over the hour ending at t.
- `temperature_min_6h` is the minimum temperature over the six hours ending at t.
- `high_wind_flag` is 1 when wind speed at t is at least 15 m/s.
- `icing_risk_flag` is 1 when temperature at t is at or below 2 °C and wind speed at t is at least 1 m/s. There is no humidity, so this is only a temperature proxy.
- `maintenance_flag` is planned (scheduled) maintenance active at t. Forced outages are not included.
- `constraint_flag` is curtailment active at t.
- `days_since_last_stop` and `recent_stop_count_24h` look only at stops at or before t. A stop is either a Stop event or the stopped state.
- `time_since_last_curtailment` is hours since the last curtailment at or before t.
- `wind_speed_forecast_t1` is wind speed at t. No numerical weather forecast is in the raw data, so this is the persistence forecast and it matches `wind_speed`.

`availability_factor` is the target at t+1:

`power_actual / power_available`

`power_available` is the stage 1 prediction for that same timestamp. On the training period it is an out-of-fold prediction. The ratio is computed only when that prediction is above 5% of rated power (102.5 kW). It is then clipped to [0, 1]. Below that threshold the factor is 1 on normal rows and 0 on every other labelled state, because dividing by a near-zero available power is unstable. If the prediction is missing, the target is null.

Availability lags, rolling windows, the availability rank and the other turbines' availability are computed from this factor, not from the SCADA availability signal. Clipping is counted in `data/prep/split_report.json`. Clips at 1 mean actual power exceeded the stage 1 prediction. Clips at 0 and those intervals are stored separately.

Stage 2 does not contain `power_actual`, `power_available`, the current state, raw event codes, or a farm total that includes the target turbine. National demand, national wind generation and a demand percentile are not in `data/raw`. A demand percentile, if added later, has to be fit on the training period only, and Elexon values have to be the ones already published at the forecast origin.

### 6. Files

| File | Contents |
|---|---|
| `data/prep/scada_merged.parquet` | Cleaned intervals, all local years, all six turbines |
| `data/prep/features.parquet` | Full series with stage 1 features and the operating state |
| `data/prep/power_available.parquet` | Stage 1 prediction of available power, one value per interval |
| `data/prep/features_stage2.parquet` | Full series with stage 2 features and the availability factor |
| `data/prep/stage1_{train,val,test}.parquet` | Normal unconstrained power model |
| `data/prep/stage2_{train,val,test}.parquet` | One-step availability model |
| `data/prep/power_curve_train.parquet` | Median curve used only to label derated intervals |
| `models/stage1_model.joblib`, `models/stage2_model.joblib` | Fitted LightGBM models |
| `results/evaluation.json` | Validation and test errors |
| `data/prep/preprocessing_report.json` | Row counts, flags, onset, regime check |
| `data/prep/split_report.json` | Stage 2 year exclusion, split sizes, availability-factor clipping |

`eda.ipynb` summarises stage 1 and stage 2 separately.



There are several possible modelling tasks:
- wind power forecasting
The Kelmarsh dataset is usually treated as a supervised time-series forecasting problem: the model receives a look-back window of past observations and predicts future values. The most common version is wind power forecasting, where the target is power output at horizons such as the next 10 minutes, the next hour, or the next day. 
- anomaly detection 
A second common use is anomaly detection: the model learns normal turbine behaviour and flags deviations from it. Event and alarm data can provide labels or additional context for interpreting those deviations.



## The target variable
For the wind power forecasting task the main target is the turbine’s power output, or the whole farm’s power output, predicted over a chosen future horizon (the next 10 minutes, the next hour, or the next day).
For the anomaly detection task there are two options:
- unsupervised: the model predicts a normal signal (for example, power from wind speed), and the error between predicted and actual values is used as an anomaly score; there is no target label;
- supervised: the target is an anomaly label (normal / abnormal), which we would have to create from the events/alarms data.

## Experiment tracking
Experiment - Solution Architecture - Metrics - Pros - Cons
2-stage basic - Stage 1 LightGBM on normal data, predicts power production under normal operation - Metrics - Pros - Cons
                Stage 2 LightGBM on all data, predicts multiplier to prediction on stage 1
                Whole pipiline at time t predicts actual power production at t+1 as 
                predicted normal power production at t+1 (from stage 1) * predicted availability_factor at t+1 (from stage 2)