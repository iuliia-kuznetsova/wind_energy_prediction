# e06 — Freeze e05 as the baseline for e07–e13

| | |
| --- | --- |
| Parent | e05 |
| How to run | `python experiments/e06/src/main_e06.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_e06.py`.

Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
