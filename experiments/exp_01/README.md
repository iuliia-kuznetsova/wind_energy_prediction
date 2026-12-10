# exp_01 — LightGBM / LightGBM baseline, monotone, ratio 1.00

| | |
| --- | --- |
| Parent | none |
| How to run | `python experiments/exp_01/src/main_exp_01.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_exp_01.py`.

Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
