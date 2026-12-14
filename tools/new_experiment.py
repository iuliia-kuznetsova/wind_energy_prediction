"""Copy experiments/_template into experiments/<id>/ and apply the declared config patch."""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.experiment_specs import LADDER_ORDER, SPECS

TEMPLATE = ROOT / "experiments" / "_template"
SKIP_DIRS = {"__pycache__", "models", "results", "logs", "mlflow_artifacts"}


def _apply_assigns(text: str, assigns: dict[str, str]) -> str:
    for name, value in assigns.items():
        pattern = rf"^({re.escape(name)}(?:\s*:\s*[^=]+)?\s*=\s*).*$"
        updated, n = re.subn(pattern, rf"\g<1>{value}", text, count=1, flags=re.M)
        if n != 1:
            raise RuntimeError(f"Could not set {name} = {value} (matches={n})")
        text = updated
    return text


def _apply_nested(text: str, nested: dict[str, dict[str, str]]) -> str:
    for block_name, fields in nested.items():
        header = f"{block_name} = {{"
        start = text.find(header)
        if start < 0:
            raise RuntimeError(f"Could not find {block_name}")
        end = text.find("\n}", start)
        if end < 0:
            raise RuntimeError(f"Could not find end of {block_name}")
        block = text[start:end]
        for key, value in fields.items():
            if value is None:
                pattern = rf'\n    "{re.escape(key)}":\s*.*,'
                updated, n = re.subn(pattern, "", block, count=1)
                if n != 1:
                    raise RuntimeError(f"Could not remove {block_name}[{key}] (matches={n})")
                block = updated
                continue
            pattern = rf'("{re.escape(key)}":\s*).*,'
            updated, n = re.subn(pattern, rf"\g<1>{value},", block, count=1)
            if n != 1:
                raise RuntimeError(f"Could not set {block_name}[{key}] (matches={n})")
            block = updated
        text = text[:start] + block + text[end:]
    return text


def _readme(exp_id: str, spec: dict) -> str:
    allowed = ", ".join(f"`{name}`" for name in spec.get("allowed", [f"config_{exp_id}.py"]))
    notes = spec.get("notes", "")
    extra = f"\n\n{notes}\n" if notes else "\n"
    return (
        f"# {exp_id} — {spec['title']}\n\n"
        f"| | |\n"
        f"| --- | --- |\n"
        f"| Parent | {spec.get('parent') or 'none'} |\n"
        f"| How to run | `python experiments/{exp_id}/src/main_{exp_id}.py` |\n"
        f"| Status | not recorded |\n\n"
        f"**Allowed differences** vs `experiments/_template/`: {allowed}.\n"
        f"{extra}"
        "Val MAE is slightly optimistic: validation is used for early stopping, "
        "threshold selection and the gated blend grid.\n"
    )


def create_experiment(exp_id: str, *, force: bool = False) -> Path:
    if exp_id not in SPECS:
        raise SystemExit(f"Unknown experiment {exp_id}. Known: {', '.join(LADDER_ORDER)}")
    spec = SPECS[exp_id]
    dest = ROOT / "experiments" / exp_id
    if dest.exists():
        if not force:
            raise SystemExit(f"{dest} already exists (pass --force to replace src/README only)")
        src_dir = dest / "src"
        if src_dir.exists():
            shutil.rmtree(src_dir)
        readme = dest / "README.md"
        if readme.exists():
            readme.unlink()
    dest.mkdir(parents=True, exist_ok=True)
    src_dest = dest / "src"
    src_dest.mkdir(parents=True, exist_ok=True)
    for path in (TEMPLATE / "src").rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        rel = path.relative_to(TEMPLATE / "src")
        target = src_dest / rel
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        if path.suffix == ".pyc" or path.name == "config_template.py":
            continue
        if path.name == "main_template.py":
            target = src_dest / f"main_{exp_id}.py"
            shutil.copy2(path, target)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)

    config_text = (TEMPLATE / "src" / "config_template.py").read_text(encoding="utf-8")
    config_text = _apply_assigns(config_text, spec.get("assigns", {}))
    config_text = _apply_nested(config_text, spec.get("nested", {}))
    (src_dest / f"config_{exp_id}.py").write_text(config_text, encoding="utf-8")
    (dest / "README.md").write_text(_readme(exp_id, spec), encoding="utf-8")
    hasher = hashlib.sha256()
    for path in sorted(item for item in (TEMPLATE / "src").glob("*.py") if item.is_file()):
        hasher.update(path.name.encode("utf-8"))
        hasher.update(b"\n")
        hasher.update(path.read_bytes())
    (dest / "template_sha256.txt").write_text(hasher.hexdigest() + "\n", encoding="utf-8")
    print(f"created {dest}")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a self-contained experiment from _template")
    parser.add_argument("experiment_id", nargs="?", help="e01, e01b, … a3")
    parser.add_argument("--all", action="store_true", help="Create every ladder experiment")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    ids = LADDER_ORDER if args.all else [args.experiment_id]
    if not ids or ids == [None]:
        parser.error("pass an experiment id or --all")
    for exp_id in ids:
        create_experiment(exp_id, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
