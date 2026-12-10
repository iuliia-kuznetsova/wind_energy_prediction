# E15 Multiclass on the expanded split

**Tried.** E13 rerun on the E14 split.

**Why it failed.** Val MAE 37.64 to 37.03 kW but test 34.68 to 34.84 kW; stopped/derated MAE worse.

**Rerun.** Tag pre-cleanup. 
un_expanded_split_multiclass.py is not wired to cleaned src/.
