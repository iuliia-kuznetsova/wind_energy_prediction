# e13 — Multiclass outage classifier

| | |
| --- | --- |
| Parent | e12 |
| How to run | `python experiments/e13/src/main_e13.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_e13.py`.

Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
