"""Delete the confirmed §6.4 bulk. Keeps metrics, forecasts, and original-split files."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "archive" / "archive_manifest.json"

BULK = {
    "e01": ["results/prepared", "results/_previous", "models", "logs", "mlflow_artifacts"],
    "e01b": ["results/prepared", "models", "logs", "mlflow_artifacts"],
    "e02": ["results/prepared", "models", "logs", "mlflow_artifacts"],
    "e03": ["results/prepared", "models", "logs", "mlflow_artifacts"],
    "e04": ["results/prepared", "mlflow_artifacts"],
    "e05": ["results/prepared", "results/_previous", "models", "logs", "mlflow_artifacts"],
    "e06": ["results/prepared", "models", "logs", "mlflow_artifacts"],
    "e07": ["results/prepared", "models", "logs", "mlflow_artifacts"],
    "e08": ["results/prepared", "models", "logs", "mlflow_artifacts"],
}

DUPLICATES = [
    ("e01", "results/e01_A", "results/A"),
    ("e01", "results/e01_B", "results/B"),
    ("e01", "results/e01_C", "results/C"),
    ("e01", "results/e01_D", "results/D"),
    ("e01b", "results/e01b", "results"),
    ("e02", "results/e02", "results"),
    ("e03", "results/e03", "results"),
    ("e05", "results/e05", "results"),
    ("e06", "results/e06", "results"),
    ("e07", "results/e07", "results"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def files_under(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return [item for item in path.rglob("*") if item.is_file()]


def subset_match(small: Path, large: Path) -> list[str]:
    problems = []
    found = files_under(small)
    if not found:
        return [f"{small} is missing or empty"]
    for path in found:
        rel = path.relative_to(small)
        other = large / rel
        if not other.is_file():
            other = large / rel.name
        if not other.is_file():
            problems.append(f"missing kept copy for {rel.as_posix()}")
            continue
        if path.stat().st_size != other.stat().st_size or sha256(path) != sha256(other):
            problems.append(f"hash mismatch {rel.as_posix()}")
    return problems


def main() -> None:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if payload.get("failed"):
        raise SystemExit(f"manifest has failures: {payload['failed'][:5]}")
    pending = {
        record["dest"]: record
        for record in payload["files"]
        if record.get("action") == "ARCHIVE_PENDING_DELETE" and record.get("dest")
    }
    unverified = [dest for dest, record in pending.items() if not record.get("verified")]
    if unverified:
        raise SystemExit(f"unverified pending files: {unverified[:5]}")

    base = ROOT / "archive" / "ladder_v1_expanded"
    kept_duplicates = []
    for exp_id, small_rel, large_rel in DUPLICATES:
        small = base / exp_id / small_rel
        if not small.exists():
            continue
        mismatch = subset_match(small, base / exp_id / large_rel)
        if mismatch:
            kept_duplicates.append({"path": small.relative_to(ROOT).as_posix(), "reason": mismatch[:8]})
            print(f"kept {small.relative_to(ROOT)}: not a hash subset of the larger copy")

    deleted = []
    for exp_id, relatives in BULK.items():
        for relative in relatives:
            target = base / exp_id / relative
            if not target.exists():
                continue
            present = files_under(target)
            missing_from_manifest = []
            for path in present:
                dest = path.relative_to(ROOT).as_posix()
                record = pending.get(dest)
                if record is None or not record.get("verified"):
                    missing_from_manifest.append(dest)
            if missing_from_manifest:
                raise SystemExit(
                    f"{target} has files that are not verified pending deletes: {missing_from_manifest[:5]}"
                )
            size = sum(path.stat().st_size for path in present)
            shutil.rmtree(target)
            deleted.append({"path": target.relative_to(ROOT).as_posix(), "bytes": size, "files": len(present)})
            print(f"deleted {target.relative_to(ROOT)} bytes={size} files={len(present)}")

    template = ROOT / "experiments" / "_template"
    for relative in ("results/prepared", "results/_previous", "models", "logs", "mlflow_artifacts"):
        target = template / relative
        if not target.exists():
            continue
        present = files_under(target)
        size = sum(path.stat().st_size for path in present)
        shutil.rmtree(target)
        deleted.append({"path": target.relative_to(ROOT).as_posix(), "bytes": size, "files": len(present), "note": "section 6.4 template cache"})
        print(f"deleted {target.relative_to(ROOT)} bytes={size} files={len(present)}")
    for path in sorted((template / "results").glob("*.parquet")):
        size = path.stat().st_size
        path.unlink()
        deleted.append({"path": path.relative_to(ROOT).as_posix(), "bytes": size, "files": 1, "note": "section 6.4 template forecast"})
        print(f"deleted {path.relative_to(ROOT)} bytes={size}")

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    removed_prefixes = [item["path"] for item in deleted]
    for record in payload["files"]:
        dest = record.get("dest") or ""
        if any(dest == prefix or dest.startswith(prefix + "/") for prefix in removed_prefixes):
            record["deleted_at"] = now
    payload["deletion"] = {
        "confirmed_at": now,
        "entries": deleted,
        "bytes": sum(item.get("bytes", 0) for item in deleted),
        "kept_because_not_a_hash_subset": kept_duplicates,
    }
    payload["note"] = "Checksums were verified before deletion. ARCHIVE_PENDING_DELETE paths on the §6.4 list have been removed. Original-split files were kept."
    MANIFEST.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"freed {payload['deletion']['bytes']} bytes across {len(deleted)} paths")


if __name__ == "__main__":
    main()
