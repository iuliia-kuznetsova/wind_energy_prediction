# e10 — Gated stop/derate correction

| | |
| --- | --- |
| Parent | e09 |
| How to run | `python experiments/e10/src/main_e10.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_e10.py`.


NESO_PRESET is none until e09's winner is known; update after e09 if a NESO preset is accepted.
Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
