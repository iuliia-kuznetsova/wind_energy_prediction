# e05 — RMSE depth 5 monotone stage 1; Quantile depth 6 stage 2

| | |
| --- | --- |
| Parent | e04 |
| How to run | `python experiments/e05/src/main_e05.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_e05.py`.

Cap/ratio are taken from experiments/e01/results/winning_preset.json (e01 winner C: cap off, ratio 1.25). Parent e04 is REJECTED_COLLAPSED (no delivered MAE); chain still continues from e04.

Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
