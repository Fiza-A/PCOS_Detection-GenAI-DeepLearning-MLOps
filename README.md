# PCOS-MLOps

**Explainable PCOS screening across the full ML lifecycle**: synthetic data (GenAI), a deep-learning classifier (DLNN), MLOps governance, and **Aria**, an agentic assistant built on a fine-tuned Liquid AI LFM3 that you can talk to out loud. Everything comes together in a React website.

> Academic project. Not a medical device, not clinically validated, and not a diagnosis.

## Highlights

| | |
|---|---|
| **Test performance** (82 held-out patients) | ROC-AUC **0.970** (95% CI 0.932–0.994), sensitivity **0.926**, specificity **0.891** |
| **Cross-validated** (5×5 CV, 459 patients) | DLNN 0.936 · random forest 0.954 · gradient boosting 0.943 · logistic regression 0.921 |
| **Leakage check** | Without ultrasound inputs, ROC-AUC falls to 0.862, so much of the signal comes from diagnostic criteria |
| **Synthetic data** | TVAE keeps signal (TSTR 0.868); CTGAN does not (0.561); neither helps augmentation, so both stay `REVIEW_REQUIRED` |
| **MLOps** | Quality gate PASS → model registered, deployment-ready (manual deploy) |
| **Aria** | LFM3-1.7B tool-calling agent, 6 tools, live voice conversation, animated face, doctor booking, offline "quick mode" |

## Project structure

```text
PCOS_Detection-GenAI-DeepLearning-MLOps/
├── run_pipeline.py          one command: GENAI → DLNN → experiments → MLOPS → agent data
├── requirements.txt         pinned Python stack (pandas, torch, sdv, scikit-learn, shap…)
│
├── GENAI/                   Phase 1–2 · data audit + CTGAN/TVAE synthetic data
│   ├── run_genai.py
│   ├── src/                 audit, splits, generators, fidelity/privacy evaluation, quality gate, import_dataset.py
│   ├── configs/  tests/
│   └── docs/                phase_1_data_audit/, phase_2_generators/
│
├── DLNN/                    Phase 3 · deep-learning classifier
│   ├── run_dl.py
│   ├── src/                 preprocess, model, train, evaluate, explain (SHAP), experiments, predict, local_explain
│   ├── dashboard/           original single-page demo
│   ├── tests/
│   └── docs/phase_3_dlnn/   phase reports 3.0–3.6
│
├── MLOPS/                   lineage, experiment tracking, quality gate, registry, monitoring
│   ├── run_mlops.py  run_monitoring.py
│   └── src/  configs/  tests/
│
├── AGENTIC_AI/              Aria · LFM3 agent, tools, quick mode, clinicians, fine-tuning
│   ├── src/  configs/  tests/
│   ├── knowledge/           PCOS guideline knowledge base Aria answers from (pcos_kb.json)
│   ├── profiles/            fictional sample user Diya (sample_diya.json)
│   └── finetune/            SFT dataset builder, LoRA training (local + Colab notebooks),
│                            tool-calling evaluation, report script, Ollama Modelfile
│
└── WEBSITE/
    ├── backend/             FastAPI (server.py) - serves the API and the built site; tests/
    └── frontend/            React + TypeScript + Tailwind + Motion
```

Each module has its own README: [GENAI](GENAI/README.md) · [DLNN](DLNN/README.md) · [MLOPS](MLOPS/README.md) · [AGENTIC_AI](AGENTIC_AI/README.md) · [WEBSITE](WEBSITE/README.md).

## Quick start (Windows, CPU only)

**Prerequisites:** Python 3.11+, Node.js 18+, and optionally [Ollama](https://ollama.com) for full LFM3 conversation.

```powershell
# 1. Environment
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -r AGENTIC_AI/requirements.txt

# 2. Get the data (gitignored): download "Polycystic ovary syndrome (PCOS)" by Prasoon Kottarathil
#    from Kaggle, then import the Excel file as-is:
python GENAI/src/import_dataset.py C:\path\to\PCOS_data_without_infertility.xlsx

# 3. Run everything (~5-8 min): audit, CTGAN/TVAE, DLNN train/eval/SHAP, experiments, MLOps, agent data
python run_pipeline.py

# 4. Build the website once, then start it
cd WEBSITE\frontend; npm install; npm run build; cd ..\..
python WEBSITE\backend\server.py          # open http://127.0.0.1:8000

# 5. (Optional) full LFM3 brain for Aria - otherwise she runs in quick mode
ollama pull hf.co/LiquidAI/LFM3-1.7B-GGUF:Q4_K_M
```

## The website

- **Assessment**: 7 friendly steps; every question is optional; BMI and ratios are auto-calculated.
- **Result**: probability gauge and a chart of which answers raised or lowered the estimate (integrated gradients on the network).
- **Talk to Aria**: press *Start talking* for a hands-free spoken conversation. Aria blinks, follows your cursor with her eyes, lip-syncs while speaking, and shows every tool call behind her answers. She is also a chat bubble on every page.
- **Doctors and booking**: demo directory of six clinicians (gynaecology, endocrinology, fertility, dermatology, nutrition, psychology) with experience, languages, fees and live slots. Booking takes three steps and ends with an add-to-calendar file. The clinicians are fictional and clearly labelled as a demo.
- **Profile (personalised Aria)**: sign in as **Diya**, a fictional sample user with her own story, goals, concerns, cycle log, lifestyle, preferences and a saved assessment. Aria greets her by name, relates answers to her goals and matches her preferred tone. The profile shapes the conversation only; every number still comes from the model.
- **Research**: all metrics with confidence intervals, baselines, leakage ablation, calibration and synthetic-data utility.

Voice uses the browser's built-in Web Speech API: free, with no keys. Live listening works in Chrome, Edge and Safari; spoken replies work in every modern browser.

## Aria and LFM3 (agentic AI)

Aria uses [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) (released Oct 2026, LFM Open License v1.0), chosen for tool calling on a laptop CPU. Compatibility was verified against its real chat template, which uses XML-style tool calls and a `<think>` block (disabled for speed). Fine-tuning is LoRA on conversations generated from **train-split patients only**, with tool results from the real DLNN: 1,812 train and 399 eval conversations. It runs on a free Colab GPU; see [AGENTIC_AI/README.md](AGENTIC_AI/README.md) for training, evaluation (base vs fine-tuned tool accuracy) and Ollama packaging.

## Research findings worth reporting

Details: [DLNN/docs/phase_3_dlnn/PHASE_3_6_ROBUSTNESS.md](DLNN/docs/phase_3_dlnn/PHASE_3_6_ROBUSTNESS.md).

1. **Deep learning does not beat tree ensembles** on 541 tabular rows; the intervals overlap.
2. **Diagnostic-criteria leakage is real**: follicle counts are the top two SHAP features, and removing ultrasound inputs drops CV ROC-AUC 0.936 → 0.862 (0.821 without all Rotterdam proxies).
3. **One test split is optimistic**: test ROC-AUC 0.970 vs CV mean 0.936.
4. **Probabilities are calibrated at the extremes, over-confident mid-range** (ECE 0.079).
5. **CTGAN synthetic data is not useful for training** (TSTR 0.561) despite good aggregate fidelity, so fidelity alone should not approve synthetic data.

## Fixes made to the original code

- `GENAI/run_genai.py` crashed on a fresh run: `pandas` was never imported, the `_elapsed` helper was missing (it would crash after training finished), and the split files were required before anything created them. All three are fixed, and the full pipeline now runs from a clean clone.
- `requirements.txt` was missing `matplotlib`, `shap` and `joblib`.
- The README claimed the MLOps quality-gate minima were unset; they are configured.
- CI now also runs the artifact-free agent and website tests.

## Testing

Run each module's suite in its own process (GENAI and MLOPS both have a `quality_gate.py`, so they can't share one interpreter):

```powershell
python -m pytest AGENTIC_AI/tests WEBSITE/backend/tests   # 46 artifact-free tests (agent, quick mode, booking, profiles, API) - run in CI
python -m pytest DLNN/tests                               # 73, need the generated artifacts
python -m pytest DLNN/dashboard/test_dashboard.py         # 6
python -m pytest GENAI/tests                              # 12
python -m pytest MLOPS/tests                              # 14
cd WEBSITE/frontend; npm run build                        # strict TypeScript + production build - run in CI
```

After a full `run_pipeline.py`, all 146 tests pass.

## Responsible use

One dataset from one region (Kerala, India), with no external or clinical validation. Several inputs are themselves diagnostic criteria. Answers stay in the browser tab and in server memory for the session only; monitoring logs record only outcomes. Aria identifies herself as an AI, never gives medication advice, and directs urgent symptoms to emergency care.
