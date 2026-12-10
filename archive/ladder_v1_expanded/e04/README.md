# e04 — Stage 1 Quantile depth 6 monotone; stage 2 RMSE depth 6

| | |
| --- | --- |
| Parent | e03 |
| How to run | `python experiments/e04/src/main_e04.py` |
| Status | REJECTED_COLLAPSED (fold 0 held-out max 408.5 kW; no delivered MAE) |

**Allowed differences** vs `experiments/_template/`: `config_e04.py`.

Cap/ratio are taken from experiments/e01/results/winning_preset.json (e01 winner C: cap off, ratio 1.25). Single change vs e03: stage 1 Quantile:alpha=0.5.

Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
