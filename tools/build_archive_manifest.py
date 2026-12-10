"""Archive v1 experiment trees and record SHA-256 checksums. Does not delete bulk data."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PAIRS = [
    ("experiments/E01_two_stage_lightgbm", "experiments/_archive/E01"),
    ("experiments/E02_E03_catboost_rmse_monotone", "experiments/_archive/E02_E03"),
    ("experiments/E04_catboost_quantile_stage1", "experiments/_archive/E04"),
    ("experiments/E05_rmse_s1_quantile_s2", "experiments/_archive/E05"),
    ("experiments/E06_two_stage_basic_original_split", "experiments/_archive/E06"),
    ("experiments/E07_stop_derate_classifier", "experiments/_archive/E07"),
    ("experiments/E08_stage1_residual_calibration", "experiments/_archive/E08"),
    ("experiments/E09_neso_demand_features", "experiments/_archive/E09"),
    ("experiments/E10_gated_stop_derate_correction", "experiments/_archive/E10"),
    ("experiments/E11_stage1_sample_weighting", "experiments/_archive/E11"),
    ("experiments/E12_derate_classifier", "experiments/_archive/E12"),
    ("experiments/E13_multiclass_original_split", "experiments/_archive/E13"),
    ("experiments/E14_expanded_training_window", "experiments/_archive/E14"),
    ("experiments/E15_multiclass_expanded_split", "experiments/_archive/E15"),
]

LADDER = [
    "e01", "e01b", "e02", "e03", "e04", "e05", "e06", "e07", "e08",
    "e09", "e10", "e11", "e12", "e13", "a1", "a2", "a3",
]

TEMPLATE_CHECKS = [
    ("results/template_smoke", "archive/template_checks/template_smoke"),
    ("results/template_legacy_match", "archive/template_checks/template_legacy_match"),
    ("results/template_ladder_reference", "archive/template_checks/template_ladder_reference"),
    ("experiments/_template/results/template", "archive/template_checks/template_run"),
]

PENDING_PARTS = {"prepared", "_previous", "models", "logs", "mlflow_artifacts"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def files_under(root: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if not root.exists():
        return out
    for path in root.rglob("*"):
        if path.is_file():
            out[path.relative_to(root).as_posix()] = path
    return out


def git_mv(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "mv", src.as_posix(), dest.as_posix()],
        cwd=ROOT,
        check=True,
    )


def _strip_original(name: str) -> str:
    return name[len("original/") :] if name.startswith("original/") else name


def resume() -> None:
    manifest_path = ROOT / "archive" / "archive_manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    remaining: list[tuple[Path, Path]] = []
    for exp_id in LADDER:
        src = ROOT / "experiments" / exp_id
        dest = ROOT / "archive" / "ladder_v1_expanded" / exp_id
        if src.exists():
            remaining.append((src, dest))
    for src_rel, dest_rel in TEMPLATE_CHECKS:
        src = ROOT / src_rel
        dest = ROOT / dest_rel
        if src.exists():
            remaining.append((src, dest))
    for src, dest in remaining:
        git_mv(src, dest)
        print(f"moved {src.relative_to(ROOT)} -> {dest.relative_to(ROOT)}")
    archive_dup = ROOT / "experiments" / "_archive"
    if archive_dup.exists():
        subprocess.run(["git", "rm", "-r", "experiments/_archive"], cwd=ROOT, check=True)
        print("removed duplicate experiments/_archive")
    failed = []
    for record in payload["files"]:
        if record["action"] == "DELETE_DUPLICATE":
            gone = not (ROOT / record["source"]).exists()
            record["verified"] = gone
            if not gone:
                failed.append(record["source"])
            continue
        dest = ROOT / record["dest"]
        if not dest.exists() or sha256(dest) != record["sha256"] or dest.stat().st_size != record["bytes"]:
            record["verified"] = False
            failed.append(record["dest"])
        else:
            record["verified"] = True
    payload["verified_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload["failed"] = failed
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"verified={sum(1 for r in payload['files'] if r['verified'])} failed={len(failed)}")
    if failed:
        raise SystemExit(f"checksum failures: {failed[:10]}")


def main() -> None:
    duplicate_report = []
    identical = True
    for left_rel, right_rel in PAIRS:
        left = files_under(ROOT / left_rel)
        right_raw = files_under(ROOT / right_rel)
        right = {_strip_original(name): path for name, path in right_raw.items()}
        same_names = set(left) == set(right)
        mismatches = []
        if same_names:
            for name in sorted(left):
                if sha256(left[name]) != sha256(right[name]):
                    mismatches.append(name)
        identical_pair = same_names and not mismatches
        identical = identical and identical_pair
        duplicate_report.append(
            {
                "left": left_rel,
                "right": right_rel,
                "prefix_ignored": "original/",
                "same_names": same_names,
                "mismatches": mismatches,
                "identical": identical_pair,
            }
        )
        print(f"compare {left_rel}: identical={identical_pair} files={len(left)}")
    if not identical:
        raise SystemExit("E* and _archive differ after ignoring original/; refusing to drop a duplicate")

    moves: list[tuple[Path, Path, str]] = []
    for left_rel, _right in PAIRS:
        src = ROOT / left_rel
        moves.append((src, ROOT / "archive" / "original_split_E01_E15" / src.name, "ARCHIVE"))

    for exp_id in LADDER:
        moves.append(
            (ROOT / "experiments" / exp_id, ROOT / "archive" / "ladder_v1_expanded" / exp_id, "ARCHIVE")
        )
    for src_rel, dest_rel in TEMPLATE_CHECKS:
        moves.append((ROOT / src_rel, ROOT / dest_rel, "ARCHIVE"))

    records = []
    for src, dest, action in moves:
        for path in sorted(files_under(src).values()):
            rel = path.relative_to(src).as_posix()
            pending = any(part in PENDING_PARTS for part in Path(rel).parts)
            records.append(
                {
                    "source": path.relative_to(ROOT).as_posix(),
                    "dest": (dest / rel).relative_to(ROOT).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                    "action": "ARCHIVE_PENDING_DELETE" if pending else action,
                    "reason": (
                        "regenerable bulk; deletion waits for confirmation"
                        if pending
                        else "archive of the previous ladder or template check"
                    ),
                    "verified": False,
                }
            )
        print(f"hashed {src.relative_to(ROOT)}")

    archive_files = files_under(ROOT / "experiments" / "_archive")
    records.append(
        {
            "source": "experiments/_archive",
            "dest": None,
            "bytes": sum(path.stat().st_size for path in archive_files.values()),
            "sha256": None,
            "action": "DELETE_DUPLICATE",
            "reason": "same files as experiments/E01–E15 once the extra original/ folder is ignored",
            "verified": False,
        }
    )

    manifest_path = ROOT / "archive" / "archive_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "Checksums recorded before the move. Deletion of ARCHIVE_PENDING_DELETE has not been done.",
        "duplicate_comparison": duplicate_report,
        "files": records,
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {manifest_path} records={len(records)}")

    for src, dest, _action in moves:
        git_mv(src, dest)
        print(f"moved {src.relative_to(ROOT)} -> {dest.relative_to(ROOT)}")

    subprocess.run(["git", "rm", "-r", "experiments/_archive"], cwd=ROOT, check=True)
    print("removed duplicate experiments/_archive")

    failed = []
    for record in records:
        if record["action"] == "DELETE_DUPLICATE":
            gone = not (ROOT / record["source"]).exists()
            record["verified"] = gone
            if not gone:
                failed.append(record["source"])
            continue
        dest = ROOT / record["dest"]
        if not dest.exists() or sha256(dest) != record["sha256"] or dest.stat().st_size != record["bytes"]:
            record["verified"] = False
            failed.append(record["dest"])
        else:
            record["verified"] = True
    payload["verified_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload["failed"] = failed
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"verified={sum(1 for r in records if r['verified'])} failed={len(failed)}")
    if failed:
        raise SystemExit(f"checksum failures: {failed[:10]}")


if __name__ == "__main__":
    if "--resume" in sys.argv:
        resume()
    else:
        main()
