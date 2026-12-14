"""tune_s2 continuation. Imports the pilot into a fresh study and fits the remaining trials."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import SEED  # noqa: E402
from src.logging_setup import setup_logging  # noqa: E402
from src.optuna_stage2 import ObjectiveMismatch, run_continuation  # noqa: E402
from src.paths import RESULTS_DIR  # noqa: E402
from src.utils import install_read_guard, prepare_run_dirs, seed_everything, setup_run_log  # noqa: E402

log = logging.getLogger("main")


def main() -> int:
    prepare_run_dirs()
    setup_logging("main")
    setup_run_log("tune_s2")
    seed_everything(SEED)
    files_read = RESULTS_DIR / "files_read.txt"
    previous = files_read.read_text(encoding="utf-8") if files_read.exists() else ""
    install_read_guard()
    log.info("read guard installed")
    try:
        return run_continuation(previous)
    except ObjectiveMismatch as exc:
        log.error("%s", exc)
        print(exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
