# DLNN — Deep-learning PCOS classifier

DLNN owns Phase 3: a dense neural network trained on **real records only**, evaluated exactly once on a held-out test set, explained with SHAP, and stress-tested with robustness experiments.

## Run

From the project root (after GENAI has created the splits):

```powershell
python DLNN/src/preprocess_data.py   # 3.1 fit preprocessing on train only -> 58 numeric features
python DLNN/run_dl.py                # 3.3 train with early stopping (refuses to overwrite the checkpoint)
python DLNN/src/evaluate.py          # 3.4 one-time test evaluation at the fixed 0.50 threshold
python DLNN/src/explain.py           # 3.5 SHAP explanations of the test predictions
python DLNN/src/experiments.py       # 3.6 baselines, CIs, calibration, leakage ablation, TSTR
```

Or run everything with `python run_pipeline.py` from the root.

## Model

`58 → 128 (ReLU, BatchNorm, Dropout 0.3) → 64 (ReLU, BatchNorm, Dropout 0.2) → 32 (ReLU) → 1 logit`, 18,305 parameters, Adam (lr 0.001), batch 32, `BCEWithLogitsLoss` weighted by the train-set class ratio, early stopping on validation loss (patience 15), seed 42, deterministic CPU algorithms.

## Results

| | Value | Notes |
|---|---|---|
| Test ROC-AUC | 0.970 (95% CI 0.932–0.994) | 82 held-out patients |
| Test sensitivity / specificity | 0.926 / 0.891 | fixed 0.50 threshold |
| 5×5 CV ROC-AUC | 0.936 | random forest 0.954, gradient boosting 0.943, logistic regression 0.921 |
| CV ROC-AUC without ultrasound inputs | 0.862 | evidence of diagnostic-criteria leakage |

Full write-ups: `docs/phase_3_dlnn/PHASE_3_4_TEST_EVALUATION.md` and `docs/phase_3_dlnn/PHASE_3_6_ROBUSTNESS.md`.

## Files

```text
src/preprocess_data.py   train-fitted ColumnTransformer (median/mode impute, scale, one-hot)
src/model.py             PCOSDLNN architecture (single source of dimensions)
src/train.py             training loop, checkpointing, history, loss curve
src/evaluate.py          frozen-checkpoint test evaluation + reports
src/explain.py           SHAP (Deep/GradientExplainer) with integrity hashes
src/experiments.py       Phase 3.6 robustness experiments
src/predict.py           inference adapter used by the website and the agent
src/local_explain.py     per-request integrated-gradients explanation for live predictions
dashboard/               original single-page demo dashboard (python DLNN/dashboard/app.py)
tests/                   unit tests (most need the generated artifacts)
docs/phase_3_dlnn/       phase reports 3.0–3.6
```

Generated artifacts (`data/`, `models/`, `reports/`) are gitignored.
