# Glossary

Terms used for the Kelmarsh 10-minute-ahead wind-power ladder.

**MAE.** Mean absolute error, in kW. The selection metric is validation delivered MAE.

**RMSE.** Root mean squared error. Used as a training loss. It penalises large misses more than MAE.

**Bias.** Mean of prediction minus actual, in kW. Positive bias means the forecast is high on average.

**Skill vs persistence.** `1 - MAE / MAE_persistence`. Persistence predicts the previous delivered power. Skill of 0 matches persistence. Skill of 1 would be a perfect forecast.

**OOF.** Out of fold. Stage 1 training-period predictions come from five chronological timestamp folds. A row is predicted by a model that did not train on that fold.

**Monotone constraint.** A model restriction that predicted available power does not fall as `ws_capped` rises. The constraint is applied only to that feature, which is index 7.

**Quantile loss.** A training loss for a chosen quantile. `Quantile:alpha=0.5` targets the median.

**Early stopping.** Training stops when the 2023 validation score has not improved for `od_wait` rounds. The kept model is the best validation round (`use_best_model`).

**Weekly-block bootstrap.** Validation timestamps are resampled in week-long blocks, 1000 times, with seed 42. It estimates whether a validation MAE change could be noise. It does not train a model.
