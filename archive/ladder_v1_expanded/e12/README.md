# e12 — Derate-specific classifier

| | |
| --- | --- |
| Parent | e11 |
| How to run | `python experiments/e12/src/main_e12.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_e12.py`.

Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
