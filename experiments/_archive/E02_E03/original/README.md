# E02 / E03 CatBoost RMSE, monotone ws_capped

**Tried.** CatBoost RMSE both stages, depth 6, monotone {ws_capped: 1} from the first CatBoost run. E02 and E03 share this folder.

**Why it is not production.** RMSE stage 2 superseded by quantile (E05/E06). Test MAE 35.80 kW.

**Rerun.** At tag pre-cleanup the live src/modelling_*.py is already quantile stage 2. Use catboost_variant_d.md and catboost_D/evaluation.json.
