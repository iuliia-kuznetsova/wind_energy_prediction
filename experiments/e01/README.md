# e01 — Two-stage LightGBM / LightGBM, cap×ratio grid A–D

| | |
| --- | --- |
| Parent | none |
| How to run | `python experiments/e01/src/main_e01.py` |
| Status | BASELINE — winner **C** (val 37.2744, test 36.7167) |

**Allowed differences** vs `experiments/_template/`: `config_e01.py`.

Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
