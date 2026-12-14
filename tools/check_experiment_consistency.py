"""Diff each experiment's src/ against experiments/_template. config_<id>.py may differ."""

from __future__ import annotations

import ast
import argparse
import difflib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.experiment_specs import LADDER_ORDER, SPECS

TEMPLATE_SRC = ROOT / "experiments" / "_template" / "src"
FROZEN_SRC = ROOT / "experiments" / "_template_frozen" / "src"
FROZEN_EXP07_SRC = ROOT / "experiments" / "_template_frozen_exp07" / "src"
FROZEN_IDS = {f"exp_0{i}" for i in range(7)}
TUNE_EXTRA = {"tune_s1": {"optuna_stage1.py"}, "tune_s2": {"optuna_stage2.py"}}
TUNE_MISSING = {"tune_s1": set(), "tune_s2": set()}


def _body_without_module_docstring(source: str) -> tuple[str, bool]:
    tree = ast.parse(source)
    ignored = False
    if (
        tree.body
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(getattr(tree.body[0], "value", None), ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        tree.body.pop(0)
        ignored = True
    return ast.dump(tree, include_attributes=False), ignored


def _docstring_only(exp_id: str, dest_name: str, left: str, right: str) -> bool:
    left_body, left_ignored = _body_without_module_docstring(left)
    right_body, right_ignored = _body_without_module_docstring(right)
    if left_body == right_body and (left_ignored or right_ignored):
        print(f"{exp_id}: ignoring module docstring in {dest_name}")
        return True
    return False


def _template_for(exp_id: str) -> Path:
    """exp_00–exp_06 use the pre-exp_07 freeze. exp_07 uses the freeze from before the tuning-source edit."""
    if exp_id in FROZEN_IDS:
        if not FROZEN_SRC.is_dir():
            raise FileNotFoundError(f"missing frozen template {FROZEN_SRC}")
        return FROZEN_SRC
    if exp_id == "exp_07":
        if not FROZEN_EXP07_SRC.is_dir():
            raise FileNotFoundError(f"missing frozen template {FROZEN_EXP07_SRC}")
        return FROZEN_EXP07_SRC
    return TEMPLATE_SRC


def _rel_key(path: Path, exp_id: str) -> str:
    name = path.name
    if name == f"config_{exp_id}.py":
        return "config_template.py"
    if name == f"main_{exp_id}.py":
        return "main_template.py"
    return name


def _file_map(src_dir: Path, exp_id: str | None) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for path in sorted(src_dir.glob("*.py")):
        key = path.name if exp_id is None else _rel_key(path, exp_id)
        mapping[key] = path
    return mapping


EXP00_ALLOWED_DIFF = {"config_exp_00.py", "main_exp_00.py"}
EXP00_EXTRA = {"modelling_persistence.py"}
EXP00_MISSING = {"modelling_s1.py", "modelling_s2.py"}


def check_exp_00() -> list[str]:
    """exp_00 is a reference, not a ladder step. It is not in SPECS or LADDER_ORDER."""
    exp_id = "exp_00"
    src_dir = ROOT / "experiments" / exp_id / "src"
    if not src_dir.exists():
        return [f"{exp_id}: missing {src_dir}"]
    template = _file_map(_template_for(exp_id), None)
    experiment = _file_map(src_dir, exp_id)
    problems: list[str] = []
    extra = set(experiment) - set(template)
    missing = set(template) - set(experiment)
    if extra != EXP00_EXTRA:
        problems.append(
            f"{exp_id}: extra files must be {sorted(EXP00_EXTRA)}, found {sorted(extra)}"
        )
    if missing != EXP00_MISSING:
        problems.append(
            f"{exp_id}: missing files must be {sorted(EXP00_MISSING)}, found {sorted(missing)}"
        )
    for key in sorted(set(template) & set(experiment)):
        left = template[key].read_text(encoding="utf-8")
        right = experiment[key].read_text(encoding="utf-8")
        if left == right:
            continue
        dest_name = experiment[key].name
        if _docstring_only(exp_id, dest_name, left, right):
            continue
        left = left.splitlines(keepends=True)
        right = right.splitlines(keepends=True)
        if dest_name in EXP00_ALLOWED_DIFF:
            print(f"{exp_id}: allowed diff {dest_name} ({sum(1 for _ in difflib.unified_diff(left, right))} diff lines)")
            continue
        diff = "".join(difflib.unified_diff(left, right, fromfile=f"_template/{key}", tofile=f"{exp_id}/{dest_name}"))
        problems.append(f"{exp_id}: unexpected diff in {dest_name}\n{diff}")
    archive_pattern = re.compile(r"""['\"]archive[/\\]""")
    for path in sorted(src_dir.glob("*.py")):
        if archive_pattern.search(path.read_text(encoding="utf-8")):
            problems.append(f"{exp_id}: {path.name} contains an archive path")
    files_read = ROOT / "experiments" / exp_id / "results" / "files_read.txt"
    if files_read.exists():
        for line in files_read.read_text(encoding="utf-8").splitlines():
            if re.search(r"[/\\]archive[/\\]", line):
                problems.append(f"{exp_id}: files_read.txt contains an archive path: {line}")
    return problems


def check_one(exp_id: str) -> list[str]:
    spec = SPECS[exp_id]
    src_dir = ROOT / "experiments" / exp_id / "src"
    if not src_dir.exists():
        return [f"{exp_id}: missing {src_dir}"]
    allowed = set(spec.get("allowed", [f"config_{exp_id}.py"]))
    allowed.add(f"config_{exp_id}.py")
    template = _file_map(_template_for(exp_id), None)
    experiment = _file_map(src_dir, exp_id)
    problems: list[str] = []
    extra = sorted(set(experiment) - set(template))
    missing = sorted(set(template) - set(experiment))
    if extra:
        problems.append(f"{exp_id}: extra files {extra}")
    if missing:
        problems.append(f"{exp_id}: missing files {missing}")
    for key in sorted(set(template) & set(experiment)):
        left = template[key].read_text(encoding="utf-8")
        right = experiment[key].read_text(encoding="utf-8")
        if left == right:
            continue
        dest_name = experiment[key].name
        if _docstring_only(exp_id, dest_name, left, right):
            continue
        left = left.splitlines(keepends=True)
        right = right.splitlines(keepends=True)
        if dest_name in allowed or key == "config_template.py":
            print(f"{exp_id}: allowed diff {dest_name} ({sum(1 for _ in difflib.unified_diff(left, right))} diff lines)")
            continue
        diff = "".join(difflib.unified_diff(left, right, fromfile=f"_template/{key}", tofile=f"{exp_id}/{dest_name}"))
        problems.append(f"{exp_id}: unexpected diff in {dest_name}\n{diff}")
    archive_pattern = re.compile(r"""['\"]archive[/\\]""")
    for path in sorted(src_dir.glob("*.py")):
        if archive_pattern.search(path.read_text(encoding="utf-8")):
            problems.append(f"{exp_id}: {path.name} contains an archive path")
    files_read = ROOT / "experiments" / exp_id / "results" / "files_read.txt"
    if files_read.exists():
        for line in files_read.read_text(encoding="utf-8").splitlines():
            if re.search(r"[/\\]archive[/\\]", line):
                problems.append(f"{exp_id}: files_read.txt contains an archive path: {line}")
    return problems


def check_tune(exp_id: str) -> list[str]:
    """Tuning tools may differ in config, main, and one Optuna module. Nothing else."""
    src_dir = ROOT / "experiments" / exp_id / "src"
    if not src_dir.exists():
        return [f"{exp_id}: missing {src_dir}"]
    template = _file_map(_template_for(exp_id), None)
    experiment = _file_map(src_dir, exp_id)
    problems: list[str] = []
    extra = set(experiment) - set(template)
    missing = set(template) - set(experiment)
    if extra != TUNE_EXTRA[exp_id]:
        problems.append(f"{exp_id}: extra files must be {sorted(TUNE_EXTRA[exp_id])}, found {sorted(extra)}")
    if missing != TUNE_MISSING[exp_id]:
        problems.append(f"{exp_id}: missing files must be {sorted(TUNE_MISSING[exp_id])}, found {sorted(missing)}")
    allowed = {f"config_{exp_id}.py", f"main_{exp_id}.py"}
    for key in sorted(set(template) & set(experiment)):
        left = template[key].read_text(encoding="utf-8")
        right = experiment[key].read_text(encoding="utf-8")
        if left == right:
            continue
        dest_name = experiment[key].name
        if _docstring_only(exp_id, dest_name, left, right):
            continue
        left = left.splitlines(keepends=True)
        right = right.splitlines(keepends=True)
        if dest_name in allowed:
            print(f"{exp_id}: allowed diff {dest_name} ({sum(1 for _ in difflib.unified_diff(left, right))} diff lines)")
            continue
        diff = "".join(difflib.unified_diff(left, right, fromfile=f"_template/{key}", tofile=f"{exp_id}/{dest_name}"))
        problems.append(f"{exp_id}: unexpected diff in {dest_name}\n{diff}")
    archive_pattern = re.compile(r"""['\"]archive[/\\]""")
    for path in sorted(src_dir.glob("*.py")):
        if archive_pattern.search(path.read_text(encoding="utf-8")):
            problems.append(f"{exp_id}: {path.name} contains an archive path")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description="Check experiment src/ against _template")
    parser.add_argument("experiment_id", nargs="?")
    args = parser.parse_args()
    if args.experiment_id == "exp_00":
        ids = ["exp_00"]
    elif args.experiment_id:
        ids = [args.experiment_id]
    else:
        ids = [*LADDER_ORDER, "exp_00"]
        ids.extend(tune_id for tune_id in TUNE_EXTRA if (ROOT / "experiments" / tune_id / "src").is_dir())
    all_problems: list[str] = []
    for exp_id in ids:
        if exp_id == "exp_00":
            problems = check_exp_00()
        elif exp_id in TUNE_EXTRA:
            problems = check_tune(exp_id)
        elif exp_id not in SPECS:
            all_problems.append(f"unknown experiment {exp_id}")
            continue
        else:
            problems = check_one(exp_id)
        if problems:
            all_problems.extend(problems)
        else:
            print(f"{exp_id}: OK")
    if all_problems:
        print("\nFAILURES")
        for item in all_problems:
            print(item)
        return 1
    print("all experiments match the template outside allowed differences")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
