# e07 — Binary stop/derate classifier

| | |
| --- | --- |
| Parent | e06 |
| How to run | `python experiments/e07/src/main_e07.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_e07.py`.

Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
