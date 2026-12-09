from pathlib import Path

root = Path(__file__).resolve().parents[1]
dst = root / "experiments" / "_template" / "src"
pairs = [
    (root / "experiments/_archive/E09/original/add_neso_demand.py", "neso_demand.py"),
    (root / "experiments/_archive/E08/original/calibrate_stage1.py", "residual_calibrator.py"),
    (root / "experiments/_archive/E10/original/gated_stage2.py", "gated_stage2.py"),
    (root / "experiments/_archive/E12/original/derate_classifier.py", "derate_classifier.py"),
    (root / "experiments/_archive/E13/original/multiclass_outage_classifier.py", "multiclass_outage_classifier.py"),
]
repl = [
    ("src.features_engineering_stage1", "src.features_engineering_s1"),
    ("src.features_engineering_stage2", "src.features_engineering_s2"),
    ("src.modelling_stage1", "src.modelling_s1"),
    ("src.modelling_stage2", "src.modelling_s2"),
    ("src.add_neso_demand", "src.neso_demand"),
    ("src.calibrate_stage1", "src.residual_calibrator"),
]
for src, name in pairs:
    if not src.exists():
        raise SystemExit(f"missing {src}")
    text = src.read_text(encoding="utf-8")
    for old, new in repl:
        text = text.replace(old, new)
    text = text.replace(
        'ROOT = Path(__file__).resolve().parents[1]\nMODELS_DIR = ROOT / "models"',
        "from src.paths import ROOT, MODELS_DIR",
    )
    (dst / name).write_text(text, encoding="utf-8")
    print("wrote", name)
