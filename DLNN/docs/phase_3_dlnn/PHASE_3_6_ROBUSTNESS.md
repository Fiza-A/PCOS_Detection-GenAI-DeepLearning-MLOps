# Phase 3.6 — Robustness Experiments

## 1. Objective

Phase 3.4 reported one evaluation of the frozen `REAL_ONLY_BASELINE` on 82 held-out patients. This phase answers the follow-up questions a reviewer will ask about that number, **without re-opening the test set**:

1. Does the DLNN beat simpler, standard models?
2. How uncertain are the Phase 3.4 test metrics?
3. Are the predicted probabilities calibrated?
4. How much does the model depend on inputs that are part of the PCOS diagnosis itself (leakage risk flagged in Phase 1)?
5. Is the Phase 2 synthetic data useful for training (train on synthetic, test on real)?

Code: `DLNN/src/experiments.py`. Outputs: `DLNN/reports/experiments/` (`research_summary.json`, `baselines.csv`, `ablation.csv`, `bootstrap_ci.csv`, `tstr.csv`). The website's Research page renders `research_summary.json`. Runtime is about 4 minutes on a laptop CPU.

## 2. Protocol and leakage controls

| Experiment | Data used | Test set |
|---|---|---|
| Baselines, ablation | Train + validation (459 rows), repeated stratified 5×5 CV (25 folds), seed 42. Preprocessing is **re-fitted inside every fold** with the project's own `build_preprocessor`. | Not used |
| Bootstrap CIs, calibration | The saved Phase 3.4 `test_predictions.csv` (no model is re-run on test) | Read-only, already-published predictions |
| TSTR | Train on each source; score on the real **validation** partition; mean of 5 training seeds | Not used |

The DLNN in CV uses the frozen architecture, Adam (lr 0.001), batch size 32 and the train-fold class weight, trained for the official best epoch count (7). There is no inner early stopping, so each fold sees identical training settings.

CV intervals are the middle 95% of the 25 fold scores. Folds overlap, so these describe variability rather than a formal confidence interval.

## 3. Results (actual, this run)

### 3.1 Baselines — mean of 25 folds [2.5th–97.5th percentile]

| Model | ROC-AUC | Recall | Precision | F1 | Brier ↓ |
|---|---:|---:|---:|---:|---:|
| **DLNN (this project)** | **0.936** [0.882–0.981] | 0.839 | 0.755 | 0.792 | 0.096 |
| Logistic regression | 0.921 [0.854–0.974] | 0.832 | 0.755 | 0.789 | 0.104 |
| Random forest | 0.954 [0.913–0.986] | 0.824 | 0.835 | 0.826 | 0.091 |
| Gradient boosting | 0.943 [0.907–0.984] | 0.816 | 0.850 | 0.830 | 0.087 |

**Finding:** the DLNN does not outperform tree ensembles on this 459-row tabular dataset. Random forest has the highest mean ROC-AUC, and gradient boosting the best calibration. All intervals overlap heavily, so no model is clearly superior. The DLNN has the highest mean recall at the fixed 0.50 threshold, consistent with its class-weighted loss. This is a common and expected result for small tabular data, and it should be stated plainly in the report.

### 3.2 Uncertainty of the official Phase 3.4 test metrics (2,000-resample percentile bootstrap)

| Metric | Value | 95% CI |
|---|---:|---|
| Accuracy | 0.902 | 0.829 – 0.963 |
| Precision | 0.806 | 0.667 – 0.931 |
| Recall / sensitivity | 0.926 | 0.808 – 1.000 |
| Specificity | 0.891 | 0.804 – 0.964 |
| F1 | 0.862 | 0.750 – 0.945 |
| ROC-AUC | 0.970 | 0.932 – 0.994 |
| Brier score | 0.076 | 0.045 – 0.111 |

With 27 positive test patients, recall can only move in steps of about 3.7 points, and its interval spans almost 20 points. The test ROC-AUC (0.970) sits above the CV mean (0.936) but inside the CV range, so the single split was somewhat favourable.

### 3.3 Calibration (82 test predictions, 5 equal-width bins)

Brier score **0.076**, expected calibration error **0.079**. The model is well calibrated at the extremes (40 patients predicted ~7% → 0% observed; 20 predicted ~95% → 95% observed). It is **over-confident in the middle**: 6 patients predicted ~50% had a 17% observed rate, and 9 predicted ~71% had 56%. Mid-range probabilities should be read with caution. Bins this small are noisy.

### 3.4 Leakage ablation (DLNN, same CV protocol)

| Inputs | n | ROC-AUC | Recall | F1 |
|---|---:|---:|---:|---:|
| All inputs | 41 | 0.936 [0.882–0.981] | 0.839 | 0.792 |
| Without ultrasound (follicle counts L/R, follicle sizes, endometrium) | 36 | 0.862 [0.756–0.934] | 0.789 | 0.722 |
| Without diagnostic-criteria inputs (ultrasound + cycle pattern, AMH, hirsutism, acne, hair loss) | 31 | 0.821 [0.695–0.901] | 0.736 | 0.661 |

**Finding:** removing the ultrasound inputs costs about 7 ROC-AUC points, and removing all Rotterdam-criteria proxies costs about 11. This confirms the Phase 1 `POSSIBLE_LEAKAGE` concern and matches Phase 3.5 SHAP, where right and left follicle counts are the two most important features. A large part of the model's discrimination comes from information that is itself used to diagnose PCOS. As a **pre-ultrasound screening tool**, realistic performance is closer to ROC-AUC ≈ 0.82–0.86 than 0.97.

### 3.5 Train on synthetic, test on real (TSTR; real validation partition, 5 seeds)

| Training data | Rows | ROC-AUC | Recall | F1 |
|---|---:|---:|---:|---:|
| Real training data | 378 | 0.909 | 0.792 | 0.735 |
| CTGAN synthetic only | 378 | 0.561 | 0.869 | 0.482 |
| TVAE synthetic only | 378 | 0.868 | 0.831 | 0.711 |
| Real + CTGAN | 756 | 0.883 | 0.746 | 0.702 |
| Real + TVAE | 756 | 0.894 | 0.800 | 0.729 |

**Finding:** CTGAN data carries almost no usable signal for this task (ROC-AUC 0.56, near chance), despite good aggregate categorical and association fidelity. This shows why fidelity scores alone were rightly not treated as approval. TVAE data retains most of the signal (0.87), but **neither generator improves on real data when used for augmentation**. This is downstream evidence supporting the `REVIEW_REQUIRED` status from Phase 2: neither is approved, and the real-only baseline remains the right choice.

## 4. Reproducibility note

Re-running the full pipeline from the public dataset on a fresh machine (pinned requirements, CPU) reproduced Phase 3.3/3.4 closely. The best epoch was again 7 (validation loss 0.5075 vs 0.5057), and test accuracy was 0.902 vs 0.890 (TN/FP/FN/TP 49/6/2/25 vs 48/7/2/25). Recall and ROC-AUC were unchanged to two decimals. The one-patient difference is within expected CPU and library numeric variation.

## 5. Limitations

- One dataset from one region; no external validation. All findings are descriptive.
- CV fold intervals are not formal confidence intervals; bootstrap CIs on 82 rows are wide.
- TSTR uses a single synthetic sample per generator (one seed for generation).
- The ablation defines "diagnostic-criteria inputs" by clinical reasoning (Rotterdam criteria); other definitions are possible.

## 6. Phase status

`PHASE 3.6 COMPLETE`
