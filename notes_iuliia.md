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
| 1 (main) | Forecast power output of a turbine (or the farm) **h steps ahead** under normal operation | grid operator / energy trader needs to know how much energy will be delivered; planning of maintenance windows in low-wind periods | `power_kw(t + h)` |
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
5. **2016**: drop it, or use it only for models that need just `ws` and `power_kw` (these are mostly available). Recommended: start from 2017.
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
- **Same-time variables**: `energy_kwh(t)`, `rotor_rpm(t)`, `pitch(t)`, `is_stop(t)` almost reveal `power_kw(t)`. Never use them for the target timestamp, only their past values.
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
- **Target** `power_kw(t + h)`: drop rows where the target is missing or not in normal operation. Never impute the target.
- **Features with missing values**:
  - gaps ≤ 1 hour: forward fill (causal);
  - longer gaps: fill wind speed from neighbour turbines (lagged), otherwise drop the windows that contain them;
  - add a "was missing" indicator;
  - LightGBM / XGBoost / CatBoost handle NaN natively; linear models and NNs need imputed data.
- **Outliers**: physically impossible values → NaN (section 2.1); power curve outliers excluded from the target via the normal-operation filter. Don't use the IQR rule (it marks 17% of pitch values, mostly normal stops).
- **Scaling** (linear models, NN): `StandardScaler` / `MinMaxScaler` fitted on train only.

### Feature engineering
All features computed from data up to issue time `t`.
- **Lags** of `power_kw`, `ws`, `ws_std`, `rotor_rpm`, `pitch`: `t, t−1, …, t−k` (e.g. last 1–6 hours).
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
Target: `power_kw(t + h)` per turbine, or the farm sum. Clip predictions to [0, 2,050] kW per turbine.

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
