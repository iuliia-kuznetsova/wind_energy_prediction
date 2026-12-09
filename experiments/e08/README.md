# e08 — Stage 1 residual calibration

| | |
| --- | --- |
| Parent | e07 |
| How to run | `python experiments/e08/src/main_e08.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_e08.py`.

Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
