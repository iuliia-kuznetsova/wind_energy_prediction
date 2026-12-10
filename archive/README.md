# Archive

read-only: nothing here is edited or run

This folder keeps the ladders that ladder v2 replaces. Checksums are in `archive_manifest.json`. Regenerable bulk (`results/prepared/`, `results/_previous/`, `models/`, `logs/`, `mlflow_artifacts/`) is still here. It is not deleted until that manifest is confirmed.

## Layout

| Path | What it is |
| --- | --- |
| `original_split_E01_E15/` | Original-split experiments E01–E15 |
| `ladder_v1_expanded/` | Expanded-split v1 runs `e01`, `e01b`, `e02`–`e13`, `a1`–`a3` |
| `template_checks/` | Template smoke, legacy match, ladder reference, and the template run record |

`experiments/_archive/` was the same E01–E15 tree with an extra `original/` folder. The file hashes matched after that prefix was removed, so that duplicate was removed and this copy was kept.

## Old id to new id

| Archived v1 run | v2 experiment |
| --- | --- |
| `e01` preset A | `exp_01` |
| `e01` preset C | `exp_02` |
| `e01b` | `exp_03` |
| `e02` | `exp_04` |
| `e03` | `exp_05` |
| `e04` (Quantile with monotone; collapsed) | `exp_06` (Quantile without monotone; not the same run) |

`e05`, `e06`, `e07`, and the unrun `e08`–`e13` / `a1`–`a3` folders are archived only. They are not rebuilt in this phase.

Result JSON, plots, and `decision.json` stay next to each archived experiment under `results/`. Large forecasts and models stay in that same experiment directory and are gitignored.
