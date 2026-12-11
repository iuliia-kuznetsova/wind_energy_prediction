# exp_00 compared with exp_01

exp_01 is read only. The template prediction is unclipped `power_actual` shifted one row
inside exp_01 rows with non-null `power_actual` and non-null model `power_pred`.
exp_00 `power_pred` is `persistence_template`.

## val

Rows only in exp_01: 0. Rows only in exp_00: 0.
Common rows: 314308. power_actual differs: 0.
Both persistence predictions present: 314302. Values differ: 0.
One persistence prediction is null: 0.

## test

Rows only in exp_01: 0. Rows only in exp_00: 0.
Common rows: 52604. power_actual differs: 0.
Both persistence predictions present: 52603. Values differ: 0.
One persistence prediction is null: 0.
