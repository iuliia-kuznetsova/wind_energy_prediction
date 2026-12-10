# a1 — Original-split training window (exclude 2016–2017 and turbine 4)

| | |
| --- | --- |
| Parent | e13 |
| How to run | `python experiments/a1/src/main_a1.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_a1.py`.


ANALYSIS only. Parent is a placeholder for the final accepted ladder parent.
Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
