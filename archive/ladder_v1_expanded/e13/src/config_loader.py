"""Load the single config_*.py next to this file and re-export its public names."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

_SKIP = {"config_loader"}


def _config_path() -> Path:
    here = Path(__file__).resolve().parent
    matches = [
        path
        for path in sorted(here.glob("config_*.py"))
        if path.stem not in _SKIP
    ]
    if len(matches) != 1:
        names = [path.name for path in matches]
        raise RuntimeError(
            f"Expected exactly one config_*.py in {here}, found {names}"
        )
    return matches[0]


def _load() -> ModuleType:
    path = _config_path()
    spec = importlib.util.spec_from_file_location("experiment_config", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_CFG = _load()
globals().update({key: getattr(_CFG, key) for key in dir(_CFG) if not key.startswith("_")})
CONFIG_PATH = _config_path()
