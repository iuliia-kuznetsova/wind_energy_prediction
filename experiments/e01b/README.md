# e01b — Winning e01 preset without monotone

| | |
| --- | --- |
| Parent | e01 |
| How to run | `python experiments/e01b/src/main_e01b.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_e01b.py`.


Cap/ratio are taken from experiments/e01/results/winning_preset.json (lowest expanded-validation delivered MAE among A–D). Do not set the preset by hand.
Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
