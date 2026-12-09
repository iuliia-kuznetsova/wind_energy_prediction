"""Copy production src modules into experiments/_template/src with path/import rewrites."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DST = ROOT / "experiments" / "_template" / "src"

RENAME = {
    "features_engineering_stage1.py": "features_engineering_s1.py",
    "features_engineering_stage2.py": "features_engineering_s2.py",
    "data_splitting_stage1.py": "data_splitting_s1.py",
    "data_splitting_stage2.py": "data_splitting_s2.py",
    "modelling_stage1.py": "modelling_s1.py",
    "modelling_stage2.py": "modelling_s2.py",
    "evaluating.py": "evaluation.py",
}

IMPORT_REPLACEMENTS = [
    ("src.features_engineering_stage1", "src.features_engineering_s1"),
    ("src.features_engineering_stage2", "src.features_engineering_s2"),
    ("src.data_splitting_stage1", "src.data_splitting_s1"),
    ("src.data_splitting_stage2", "src.data_splitting_s2"),
    ("src.modelling_stage1", "src.modelling_s1"),
    ("src.modelling_stage2", "src.modelling_s2"),
    ("src.evaluating", "src.evaluation"),
]

COPY_AS_IS = [
    "data_preprocessing.py",
    "outage_classifier.py",
    "prediction.py",
    "wind_bins.py",
    "inference_config.py",
]


def rewrite(text: str) -> str:
    for old, new in IMPORT_REPLACEMENTS:
        text = text.replace(old, new)
    text = text.replace(
        'ROOT = Path(__file__).resolve().parents[1]\nRAW_DIR = ROOT / "data" / "raw"\nPREP_DIR = ROOT / "data" / "prep"',
        "from src.paths import ROOT, RAW_DIR, PREP_DIR  # experiment-local",
    )
    text = text.replace(
        'ROOT = Path(__file__).resolve().parents[1]\nMODELS_DIR = ROOT / "models"',
        "from src.paths import ROOT, MODELS_DIR",
    )
    text = text.replace(
        'ROOT = Path(__file__).resolve().parents[1]\nRESULTS_DIR = ROOT / "results"',
        "from src.paths import ROOT, RESULTS_DIR",
    )
    text = text.replace(
        'ROOT = Path(__file__).resolve().parents[1]\nTRACKING_DB = ROOT / "mlflow.db"\nARTIFACT_DIR = ROOT / "mlflow_artifacts"',
        "from src.paths import ROOT, MLFLOW_DIR\nTRACKING_DB = MLFLOW_DIR / 'mlflow.db'\nARTIFACT_DIR = MLFLOW_DIR",
    )
    text = text.replace(
        "project_root = Path(__file__).resolve().parent.parent\n    logs_dir = project_root / 'logs'",
        "from src.paths import LOGS_DIR\n    logs_dir = LOGS_DIR\n    project_root = LOGS_DIR.parent",
    )
    return text


def copy_file(src_name: str, dst_name: str) -> None:
    text = (SRC / src_name).read_text(encoding="utf-8")
    text = rewrite(text)
    dest = DST / dst_name
    dest.write_text(text, encoding="utf-8")
    print(f"wrote {dest.relative_to(ROOT)}")


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    for src_name in COPY_AS_IS:
        copy_file(src_name, src_name)
    for src_name, dst_name in RENAME.items():
        copy_file(src_name, dst_name)
    # logging + mlflow from production, rewritten
    copy_file("logging_setup.py", "logging_setup.py")
    copy_file("mlflow_tracking.py", "mlflow_tracking.py")


if __name__ == "__main__":
    main()
