"""Verify NESO CSVs cover 2016–2017 and write the missing-row report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "experiments" / "_template"
if str(TEMPLATE) not in sys.path:
    sys.path.insert(0, str(TEMPLATE))

from src.neso_demand import coverage_2016_2017  # noqa: E402


def main() -> int:
    report = coverage_2016_2017()
    dest = ROOT / "results" / "neso_coverage_2016_2017.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    missing = report.get("missing_years_2016_2017") or []
    if missing:
        print(f"MISSING YEARS: {missing}", file=sys.stderr)
        return 0
    print("NESO CSVs cover 2016 and 2017")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
