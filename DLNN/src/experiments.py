"""Phase 3.6 robustness experiments for the REAL_ONLY_BASELINE DLNN.

Answers five questions a reviewer will ask, without re-opening the held-out test set:

1. Baselines     - does the DLNN beat logistic regression / random forest / gradient boosting?
2. Uncertainty   - 95% bootstrap confidence intervals for the official test metrics.
3. Calibration   - Brier score, expected calibration error and a reliability curve.
4. Ablation      - how much does the model rely on inputs that are part of the diagnosis itself?
5. TSTR          - train-on-synthetic, test-on-real utility of the CTGAN/TVAE data.

Leakage policy (same as the rest of the project):
* 1 and 4 use repeated stratified 5x5 cross-validation on train + validation (459 rows) only;
  preprocessing is re-fitted inside every fold.
* 2 and 3 re-use the saved Phase 3.4 test predictions; no model is trained or re-run on test.
* 5 trains on each data source and scores on the real validation partition.

The frozen checkpoint, fitted preprocessor, and official reports are only read.

    python DLNN/src/experiments.py          # ~1-3 minutes on CPU
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score, accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "DLNN" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from model import ModelConfig, initialize_model  # noqa: E402
from preprocess_data import build_preprocessor  # noqa: E402

PROCESSED = ROOT / "GENAI" / "data" / "processed"
SYNTHETIC = ROOT / "GENAI" / "data" / "synthetic"
REPORTS = ROOT / "DLNN" / "reports"
OUT = REPORTS / "experiments"
TARGET = "PCOS (Y/N)"
SEED = 42
THRESHOLD = 0.50
N_SPLITS, N_REPEATS = 5, 5
BOOTSTRAP = 2000

ULTRASOUND = ["Follicle No. (L)", "Follicle No. (R)", "Avg. F size (L) (mm)", "Avg. F size (R) (mm)", "Endometrium (mm)"]
# Rotterdam-criteria proxies: ovulation (cycle), hyperandrogenism signs, ovarian morphology (ultrasound, AMH).
DIAGNOSTIC = ULTRASOUND + ["Cycle(R/I)", "AMH(ng/mL)", "hair growth(Y/N)", "Pimples(Y/N)", "Hair loss(Y/N)"]


# --------------------------------------------------------------------------- data
def _feature_lists() -> tuple[list[str], list[str]]:
    metadata = json.loads((PROCESSED / "split_metadata.json").read_text(encoding="utf-8"))
    numerical = list(metadata["numerical_columns"])
    categorical = [c for c in metadata["categorical_columns"] if c != TARGET]
    return numerical, categorical


def _normalise(frame: pd.DataFrame, categorical: list[str]) -> pd.DataFrame:
    """Make categorical codes comparable across sources ('1.0' / 1 / '1' -> '1')."""
    frame = frame.copy()
    for column in categorical:
        if column in frame:
            frame[column] = frame[column].map(
                lambda v: np.nan if pd.isna(v) else (str(int(float(v))) if str(v).replace(".", "", 1).lstrip("-").isdigit() and float(v).is_integer() else str(v))
            ).astype(object)
    frame[TARGET] = pd.to_numeric(frame[TARGET]).astype(int)
    return frame


def load_partition(name: str, categorical: list[str]) -> pd.DataFrame:
    return _normalise(pd.read_csv(PROCESSED / f"{name}.csv", dtype={c: "string" for c in categorical}), categorical)


# --------------------------------------------------------------------------- models
def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_dlnn(X: np.ndarray, y: np.ndarray, epochs: int, seed: int = SEED) -> Callable[[np.ndarray], np.ndarray]:
    """Same architecture, optimiser, batch size and class weighting as the official run; fixed epoch budget."""
    _seed(seed)
    model = initialize_model(seed, ModelConfig(input_dim=X.shape[1]))
    pos_weight = torch.tensor([(y == 0).sum() / max((y == 1).sum(), 1)], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32).reshape(-1, 1)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(Xt), generator=generator)
        for start in range(0, len(Xt), 32):
            batch = order[start:start + 32]
            if len(batch) < 2:  # BatchNorm needs >1 row
                continue
            optimiser.zero_grad()
            loss_fn(model(Xt[batch]), yt[batch]).backward()
            optimiser.step()
    model.eval()

    def predict(Xn: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return torch.sigmoid(model(torch.as_tensor(Xn, dtype=torch.float32))).numpy().reshape(-1)

    return predict


def sklearn_model(estimator: Any) -> Callable[[np.ndarray, np.ndarray, int], Callable[[np.ndarray], np.ndarray]]:
    def fit(X: np.ndarray, y: np.ndarray, _epochs: int) -> Callable[[np.ndarray], np.ndarray]:
        from sklearn.base import clone

        fitted = clone(estimator).fit(X, y)
        return lambda Xn: fitted.predict_proba(Xn)[:, 1]

    return fit


MODELS: dict[str, Callable[[np.ndarray, np.ndarray, int], Callable[[np.ndarray], np.ndarray]]] = {
    "DLNN (this project)": lambda X, y, e: train_dlnn(X, y, e),
    "Logistic regression": sklearn_model(LogisticRegression(max_iter=5000, class_weight="balanced")),
    "Random forest": sklearn_model(RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=SEED, n_jobs=-1)),
    "Gradient boosting": sklearn_model(HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)),
}


# --------------------------------------------------------------------------- metrics
def scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    label = (p >= THRESHOLD).astype(int)
    tn = int(((label == 0) & (y == 0)).sum())
    fp = int(((label == 1) & (y == 0)).sum())
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "recall": float(recall_score(y, label, zero_division=0)),
        "precision": float(precision_score(y, label, zero_division=0)),
        "f1": float(f1_score(y, label, zero_division=0)),
        "accuracy": float(accuracy_score(y, label)),
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "brier": float(brier_score_loss(y, p)),
    }


def interval(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {"mean": float(arr.mean()), "low": float(np.percentile(arr, 2.5)), "high": float(np.percentile(arr, 97.5)), "std": float(arr.std(ddof=1))}


def cross_validate(data: pd.DataFrame, numerical: list[str], categorical: list[str], fit: Callable, epochs: int) -> dict[str, dict[str, float]]:
    X_raw, y = data[numerical + categorical], data[TARGET].to_numpy()
    folds: dict[str, list[float]] = {}
    splitter = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    for train_idx, test_idx in splitter.split(X_raw, y):
        pre = build_preprocessor(numerical, categorical)  # fitted inside the fold only
        X_tr = pre.fit_transform(X_raw.iloc[train_idx]).astype(np.float32)
        X_te = pre.transform(X_raw.iloc[test_idx]).astype(np.float32)
        predict = fit(X_tr, y[train_idx], epochs)
        for name, value in scores(y[test_idx], predict(X_te)).items():
            folds.setdefault(name, []).append(value)
    return {name: interval(values) for name, values in folds.items()}


# --------------------------------------------------------------------------- experiments
def run_baselines(data, numerical, categorical, epochs) -> list[dict[str, Any]]:
    rows = []
    for name, fit in MODELS.items():
        started = time.perf_counter()
        result = cross_validate(data, numerical, categorical, fit, epochs)
        rows.append({"model": name, **result})
        print(f"  {name:<22} ROC-AUC {result['roc_auc']['mean']:.3f} [{result['roc_auc']['low']:.3f}-{result['roc_auc']['high']:.3f}]  "
              f"recall {result['recall']['mean']:.3f}  ({time.perf_counter() - started:.1f}s)", flush=True)
    return rows


def run_ablation(data, numerical, categorical, epochs) -> list[dict[str, Any]]:
    sets = [("All 41 inputs", []), ("Without ultrasound", ULTRASOUND), ("Without diagnostic-criteria inputs", DIAGNOSTIC)]
    rows = []
    for label, removed in sets:
        num = [c for c in numerical if c not in removed]
        cat = [c for c in categorical if c not in removed]
        result = cross_validate(data, num, cat, MODELS["DLNN (this project)"], epochs)
        rows.append({"feature_set": label, "removed": removed, "n_inputs": len(num) + len(cat), **result})
        print(f"  {label:<36} ROC-AUC {result['roc_auc']['mean']:.3f} [{result['roc_auc']['low']:.3f}-{result['roc_auc']['high']:.3f}]", flush=True)
    return rows


def run_bootstrap_and_calibration() -> tuple[list[dict[str, float]], dict[str, Any]]:
    predictions = pd.read_csv(REPORTS / "test_predictions.csv")
    y = predictions["true_label"].to_numpy().astype(int)
    p = predictions["predicted_probability"].to_numpy().astype(float)
    official = scores(y, p)
    rng = np.random.default_rng(SEED)
    samples: dict[str, list[float]] = {}
    for _ in range(BOOTSTRAP):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        for name, value in scores(y[idx], p[idx]).items():
            samples.setdefault(name, []).append(value)
    boot = [
        {"metric": name, "value": official[name], "low": float(np.percentile(samples[name], 2.5)), "high": float(np.percentile(samples[name], 97.5))}
        for name in ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "brier")
    ]
    edges = np.linspace(0, 1, 6)
    bins, ece = [], 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (p >= low) & ((p < high) if high < 1 else (p <= high))
        if mask.sum():
            bins.append({"mean_predicted": float(p[mask].mean()), "fraction_positive": float(y[mask].mean()), "count": int(mask.sum())})
            ece += mask.sum() / len(p) * abs(p[mask].mean() - y[mask].mean())
    return boot, {"brier": official["brier"], "ece": float(ece), "bins": bins, "n_bins": 5, "test_rows": int(len(y))}


def run_tstr(numerical, categorical, epochs, seeds: int = 5) -> list[dict[str, Any]]:
    train = load_partition("train", categorical)
    validation = load_partition("validation", categorical)
    sources = {"Real training data": train}
    for generator in ("ctgan", "tvae"):
        path = SYNTHETIC / generator / f"synthetic_{generator}.csv"
        if path.is_file():
            synthetic = _normalise(pd.read_csv(path, dtype={c: "string" for c in categorical}), categorical)
            sources[f"{generator.upper()} synthetic"] = synthetic
            sources[f"Real + {generator.upper()}"] = pd.concat([train, synthetic], ignore_index=True)
    rows = []
    for label, frame in sources.items():
        pre = build_preprocessor(numerical, categorical)
        X = pre.fit_transform(frame[numerical + categorical]).astype(np.float32)
        Xv = pre.transform(validation[numerical + categorical]).astype(np.float32)
        y = frame[TARGET].to_numpy()
        runs = [scores(validation[TARGET].to_numpy(), train_dlnn(X, y, epochs, seed=SEED + s)(Xv)) for s in range(seeds)]
        row = {"training_data": label, "rows": int(len(frame)), **{k: float(np.mean([r[k] for r in runs])) for k in ("roc_auc", "recall", "f1", "brier")}}
        rows.append(row)
        print(f"  {label:<22} rows {len(frame):>4}  ROC-AUC {row['roc_auc']:.3f}  recall {row['recall']:.3f}", flush=True)
    return rows


def main() -> dict[str, Any]:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    numerical, categorical = _feature_lists()
    summary_path = REPORTS / "training_summary.json"
    epochs = int(json.loads(summary_path.read_text(encoding="utf-8"))["best_epoch"]) if summary_path.is_file() else 7
    data = pd.concat([load_partition("train", categorical), load_partition("validation", categorical)], ignore_index=True)

    print("=" * 64)
    print("PHASE 3.6 - ROBUSTNESS EXPERIMENTS (test set not re-opened)")
    print("=" * 64)
    print(f"CV data: train + validation = {len(data)} rows | {N_REPEATS}x{N_SPLITS} folds | DLNN epochs = {epochs} (official best epoch)")
    print("\n[1/4] Baselines", flush=True)
    baselines = run_baselines(data, numerical, categorical, epochs)
    print("\n[2/4] Leakage ablation (DLNN)", flush=True)
    ablation = run_ablation(data, numerical, categorical, epochs)
    print("\n[3/4] Bootstrap CIs + calibration (saved Phase 3.4 test predictions)", flush=True)
    bootstrap, calibration = run_bootstrap_and_calibration()
    for b in bootstrap:
        print(f"  {b['metric']:<12} {b['value']:.3f}  95% CI [{b['low']:.3f}, {b['high']:.3f}]")
    print(f"  Brier {calibration['brier']:.3f} | ECE {calibration['ece']:.3f}")
    print("\n[4/4] Train on synthetic, test on real (validation partition)", flush=True)
    tstr = run_tstr(numerical, categorical, epochs)

    notes = [
        f"Cross-validation intervals show the middle 95% of {N_SPLITS * N_REPEATS} fold scores; folds overlap, so they describe variability, not a formal confidence interval.",
        f"Test-metric confidence intervals are percentile bootstraps ({BOOTSTRAP} resamples) of the 82 saved test predictions.",
        "TSTR is scored on the 81-patient validation partition with 5 training seeds; it is descriptive, not an approval of the synthetic data.",
    ]
    summary = {
        "phase": "3.6",
        "created_with_seed": SEED,
        "cv": {"rows": int(len(data)), "splits": N_SPLITS, "repeats": N_REPEATS, "dlnn_epochs": epochs},
        "baselines": baselines,
        "ablation": ablation,
        "bootstrap": bootstrap,
        "calibration": calibration,
        "tstr": tstr,
        "notes": notes,
        "test_set_reopened": False,
        "runtime_seconds": round(time.perf_counter() - started, 1),
    }
    (OUT / "research_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame([{"model": r["model"], **{f"{k}_{s}": r[k][s] for k in ("roc_auc", "recall", "precision", "f1", "brier") for s in ("mean", "low", "high")}} for r in baselines]).to_csv(OUT / "baselines.csv", index=False)
    pd.DataFrame([{"feature_set": r["feature_set"], "n_inputs": r["n_inputs"], **{f"{k}_{s}": r[k][s] for k in ("roc_auc", "recall", "f1") for s in ("mean", "low", "high")}} for r in ablation]).to_csv(OUT / "ablation.csv", index=False)
    pd.DataFrame(bootstrap).to_csv(OUT / "bootstrap_ci.csv", index=False)
    pd.DataFrame(tstr).to_csv(OUT / "tstr.csv", index=False)
    print(f"\nSaved: {OUT.relative_to(ROOT)} ({summary['runtime_seconds']}s)")
    print("=" * 64)
    return summary


if __name__ == "__main__":
    main()
