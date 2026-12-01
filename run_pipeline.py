"""Run the whole project end to end: GENAI -> DLNN -> robustness experiments -> MLOPS -> agent data.

    python run_pipeline.py                 # everything (~5-8 minutes on a laptop CPU)
    python run_pipeline.py --from dlnn     # resume from a stage
    python run_pipeline.py --only mlops    # a single stage

Requires GENAI/data/raw/PCOS_data.csv (see README.md, "Get the data").
The DLNN training stage refuses to overwrite an existing checkpoint, by design:
delete DLNN/models/dl_baseline_best.pt first if you really want to retrain.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES: list[tuple[str, str, list[str]]] = [
    ("genai", "Phase 1 audit + Phase 2 CTGAN/TVAE synthetic data", ["GENAI/src/audit_dataset.py", "GENAI/run_genai.py"]),
    ("dlnn", "Phase 3 preprocessing, training, test evaluation, SHAP", [
        "DLNN/src/preprocess_data.py", "DLNN/run_dl.py", "DLNN/src/evaluate.py", "DLNN/src/explain.py"]),
    ("experiments", "Phase 3.6 baselines, CIs, calibration, ablation, TSTR", ["DLNN/src/experiments.py"]),
    ("mlops", "Lineage, quality gate, registry", ["MLOPS/run_mlops.py"]),
    ("agent", "LFM3 fine-tuning dataset (train/validation only)", ["AGENTIC_AI/finetune/build_sft_dataset.py"]),
]


def main() -> None:
    names = [s[0] for s in STAGES]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="start", choices=names, default=names[0])
    parser.add_argument("--only", choices=names)
    args = parser.parse_args()

    if not (ROOT / "GENAI" / "data" / "raw" / "PCOS_data.csv").is_file():
        sys.exit("Missing GENAI/data/raw/PCOS_data.csv - see README.md, section 'Get the data'.")

    selected = [s for s in STAGES if (s[0] == args.only if args.only else names.index(s[0]) >= names.index(args.start))]
    started = time.perf_counter()
    for name, title, scripts in selected:
        print(f"\n{'#' * 70}\n# {name.upper()}: {title}\n{'#' * 70}", flush=True)
        if name == "dlnn" and (ROOT / "DLNN" / "models" / "dl_baseline_best.pt").exists():
            print("Existing frozen checkpoint found - skipping retraining; evaluation/SHAP will re-run.", flush=True)
            scripts = [s for s in scripts if s != "DLNN/run_dl.py"]
        for script in scripts:
            print(f"\n$ python {script}", flush=True)
            result = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT)
            if result.returncode != 0:
                sys.exit(f"\nStage '{name}' failed in {script} (exit {result.returncode}).")
    print(f"\nPipeline complete in {time.perf_counter() - started:.0f}s. Start the website: python WEBSITE/backend/server.py")


if __name__ == "__main__":
    main()
