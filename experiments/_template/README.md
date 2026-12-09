# Experiment template

Source for every expanded-ladder experiment. Copy with `python tools/new_experiment.py <id>`.

This configuration matches cleaned production: expanded split, binary stop/derate classifier, no NESO, RMSE depth-5 monotone stage 1, Quantile depth-6 stage 2.

## Template checks (Phase 1, not on the ladder)

```
python experiments/_template/src/main_template.py --smoke
python experiments/_template/src/main_template.py --legacy-match
python experiments/_template/src/main_template.py
```

1. Smoke: ~2 weeks of timestamps, must contain stopped and derated rows.
2. **Legacy in-sample reference** (check a): classifier probabilities in-sample, threads unset. Recorded test **34.6821** / val **37.6413** (`results/legacy_reference.json`).
3. **Ladder reference** (check b): OOF classifier probabilities, `thread_count=8` / `n_jobs=8`. Recorded test **34.6648** / val **37.5285** (`results/ladder_reference.json`).

The ladder and the final pipeline use OOF classifier probabilities, not the in-sample check-(a) path.

Validation MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
