from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "experiments" / "_template"
EXP = TEMPLATE.resolve()


def _paths_ok(files_read: Path) -> dict:
    lines = [ln.strip() for ln in files_read.read_text(encoding="utf-8").splitlines() if ln.strip()]
    outside = []
    for line in lines:
        p = Path(line)
        try:
            p.resolve().relative_to(EXP)
        except ValueError:
            outside.append(line)
    return {
        "n_paths": len(lines),
        "all_under_template": not outside,
        "outside": outside,
        "suffixes": sorted({Path(x).suffix for x in lines}),
    }


def main() -> None:
    logs = sorted((TEMPLATE / "logs").glob("*")) if (TEMPLATE / "logs").exists() else []
    db = TEMPLATE / "mlflow_artifacts" / "mlflow.db"
    runs = []
    if db.exists():
        con = sqlite3.connect(db)
        names = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        if "runs" in names:
            cols = [r[1] for r in con.execute("PRAGMA table_info(runs)").fetchall()]
            q = "SELECT run_uuid, name, status FROM runs ORDER BY start_time"
            if "start_time" not in cols:
                q = "SELECT run_uuid, name, status FROM runs"
            runs = [{"run_uuid": r[0], "name": r[1], "status": r[2]} for r in con.execute(q)]
    payload = {
        "legacy_files_read": _paths_ok(ROOT / "results" / "template_legacy_match" / "files_read.txt"),
        "ladder_files_read": _paths_ok(ROOT / "results" / "template_ladder_reference" / "files_read.txt"),
        "mlflow_db": str(db),
        "mlflow_db_exists": db.exists(),
        "mlflow_db_bytes": db.stat().st_size if db.exists() else 0,
        "mlflow_n_runs": len(runs),
        "mlflow_run_names": [r["name"] for r in runs],
        "log_dir": str(TEMPLATE / "logs"),
        "log_count": len(logs),
        "log_names": [p.name for p in logs],
    }
    dest = ROOT / "results" / "phase1_run_audit.json"
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
