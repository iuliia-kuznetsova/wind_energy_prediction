"""Check that each experiment config differs from its parent only in the declared keys."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.experiment_specs import LADDER_ORDER, SPECS

ALWAYS_ALLOWED = {"EXPERIMENT_ID", "PARENT", "STAGE1_REUSE_FROM", "STAGE1_PREPARED_HASH_WAIVER", "STAGE2_TABLES_FROM_PARENT", "STAGE2_VAL_FORECAST_FROM_PARENT", "TUNING_SOURCE", "TUNING_PARAMS_SHA256"}


def _literal(node: ast.AST, values: dict):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.List):
        return [_literal(item, values) for item in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_literal(item, values) for item in node.elts)
    if isinstance(node, ast.Dict):
        return {
            _literal(key, values): _literal(value, values)
            for key, value in zip(node.keys, node.values)
            if key is not None
        }
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_literal(node.operand, values)
    if isinstance(node, ast.Name):
        if node.id in {"None", "True", "False"}:
            return {"None": None, "True": True, "False": False}[node.id]
        if node.id in values:
            return values[node.id]
    raise TypeError(f"unsupported config expression: {ast.dump(node)}")


def _assignments(path: Path) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            name = node.target.id
            value = node.value
        else:
            continue
        try:
            values[name] = _literal(value, values)
        except TypeError:
            continue
    return values


def check_one(exp_id: str) -> list[str]:
    spec = SPECS[exp_id]
    parent = spec.get("parent")
    if not parent:
        return []
    child_path = ROOT / "experiments" / exp_id / "src" / f"config_{exp_id}.py"
    parent_path = ROOT / "experiments" / parent / "src" / f"config_{parent}.py"
    if not child_path.exists() or not parent_path.exists():
        return [f"{exp_id}: missing config for the parent comparison"]
    child = _assignments(child_path)
    parent_values = _assignments(parent_path)
    declared = set(spec.get("declared_changes", [])) | ALWAYS_ALLOWED
    problems = []
    changed: set[str] = set()
    for key in sorted(set(child) | set(parent_values)):
        current = child.get(key)
        previous = parent_values.get(key)
        if current == previous:
            continue
        if isinstance(current, dict) and isinstance(previous, dict):
            for inner in sorted(set(current) | set(previous)):
                if current.get(inner) == previous.get(inner):
                    continue
                path = f"{key}.{inner}"
                changed.add(path)
                if path not in declared and key not in declared:
                    problems.append(
                        f"{exp_id}: {path} differs from {parent} ({previous.get(inner)!r} -> {current.get(inner)!r})"
                    )
            continue
        changed.add(key)
        if key not in declared:
            problems.append(f"{exp_id}: {key} differs from {parent} ({previous!r} -> {current!r})")
    for key in sorted(declared - ALWAYS_ALLOWED - changed):
        problems.append(f"{exp_id}: declared change {key} is identical to {parent}")
    return problems


def main() -> int:
    problems = []
    for exp_id in LADDER_ORDER:
        found = check_one(exp_id)
        if found:
            problems.extend(found)
        else:
            print(f"{exp_id}: parent config OK")
    if problems:
        print("\n".join(problems))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
