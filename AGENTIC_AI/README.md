# AGENTIC_AI — Aria, the LFM3 tool-calling assistant

Adds a fourth stage to the project: **GENAI → DLNN → MLOPS → AGENTIC_AI**.
**Aria** is a fine-tuned [LiquidAI LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) agent. She answers
questions about a user's assessment by **calling project tools** rather than inventing numbers,
and she can hold a live spoken conversation on the website (see `WEBSITE/README.md`).

```text
user ─► WEBSITE (FastAPI) ─► PCOSAgent (LFM3) ─┬─► assess_pcos_risk      → frozen DLNN (+ what-if)
                                              ├─► explain_assessment    → integrated gradients
                                              ├─► get_model_performance → Phase 3.4 report
                                              ├─► search_pcos_guidelines→ curated knowledge base
                                              ├─► describe_measurement  → feature catalog
                                              └─► find_doctors          → demo clinician directory + availability
                       (LLM unreachable?) ─► OfflineResponder: same tools + same answer templates ("quick mode")
```

## Why LFM3-1.7B

| Requirement | LFM3-1.7B |
|---|---|
| Tool calling | Trained for it; Liquid recommends it for local agents and tool use (vendor-reported BFCL v4 71.4) |
| Runs on a laptop CPU | ~1.1 GB as Q4_K_M GGUF via Ollama / llama.cpp |
| Fine-tunable on one GPU | LoRA fits on a free Colab T4 |
| License | LFM Open License v1.0 (fine for academic use; read it before any commercial use) |
| Not suited for | Long multi-step reasoning — so tools are kept to 0–1 args and the session holds the patient inputs |

### Compatibility checks performed

* **Chat template:** project training conversations were rendered through LFM3's real
  tokenizer/chat template (transformers 5.24). LFM3 emits **XML-style tool calls**
  (`<tool_call><function=name><parameter=key>…`), *not* LFM2's Pythonic format, and opens a
  `<think>` block by default. The parser handles both formats; thinking is disabled
  (`enable_thinking=False` / Ollama `think: false`) in training **and** inference, so both match.
* **Masking:** every assistant turn is prefix-stable under the template (0 skipped pairs),
  so loss is applied only to assistant tokens.
* **DLNN integration:** the full chain (fitted ColumnTransformer → PCOSDLNN → integrated
  gradients → tools → SFT generator → web API) was smoke-tested with CPU torch 2.15.
  Integrated-gradient attributions sum to P(x) − P(baseline) within 3e-4.
* **Full-scale training needs a GPU.** A CPU run of the notebook only trains on a small sample; use Colab for the full dataset.

## Layout

```text
AGENTIC_AI/
  configs/agent.yaml          LLM backend + model (env vars override)
  src/feature_catalog.py      labels, units, aliases for the 41 raw inputs (shared with the UI)
  src/service.py              single read-only path to the DLNN, explanations, reports
  src/tools.py                tool schemas + executor
  src/agent.py                system prompt + tool loop (max 4 steps, loop guard)
  src/llm_backends.py         Ollama | OpenAI-compatible | transformers; tool-call parser
  src/knowledge.py            curated PCOS guidance (2023 international guideline, WHO)
  src/responses.py            Aria's answer templates (shared by quick mode and the fine-tuning data)
  src/offline.py              quick mode: deterministic intent routing when the LLM is offline
  src/clinicians.py           fictional demo clinicians, slot generation, booking
  finetune/build_sft_dataset.py   tool-use conversations from train.csv (eval from validation.csv; test never read)
  finetune/train_lora.py          LoRA SFT with TRL, then merge
  finetune/eval_tool_calling.py   tool-selection / argument accuracy, base vs fine-tuned
  finetune/Modelfile              Ollama packaging of the fine-tuned GGUF
DLNN/src/local_explain.py  per-request integrated-gradients explanation
WEBSITE/                   FastAPI backend + React frontend
```

## Run it (Windows, CPU)

```powershell
# 0. Data + pipeline (the dataset and all artifacts are gitignored; see the root README)
pip install -r requirements.txt -r AGENTIC_AI/requirements.txt
python run_pipeline.py

# 1. Base LFM3 in Ollama (https://ollama.com)
ollama pull hf.co/LiquidAI/LFM3-1.7B-GGUF:Q4_K_M

# 2. Web app
python WEBSITE/backend/server.py        # http://127.0.0.1:8000  (API docs at /api/docs)
```

Without Ollama, Aria runs in **quick mode**: intent routing over the same tools and templates
(`offline_fallback: true` in `configs/agent.yaml`). It is less flexible, but it cannot hallucinate.
Without the DL artifacts, the assessment page explains what is missing instead of failing.

## Fine-tune

### Easiest: the notebook (your PC or Colab)

Open [`finetune/finetune_lfm3.ipynb`](finetune/finetune_lfm3.ipynb) in VS Code, select the `.venv` kernel and press **Run All**. Before that, install the fine-tuning packages once with `pip install -r AGENTIC_AI/requirements-finetune.txt ipykernel`.

The notebook does every step:
1. Scores the base model.
2. LoRA-trains, saving checkpoints so a stopped run resumes.
3. Scores the fine-tuned model and shows a before/after table.
4. Merges the adapter, converts it to GGUF and runs `ollama create pcos-lfm3`.
5. Points the website at the new model, but only if it beat the base model.

It picks the mode itself:

| Mode | Where | Data | Time |
|---|---|---|---|
| `smoke` | any CPU | 8 examples | about 30–60 min (pipeline check only) |
| `local` | laptop CPU | 180 examples balanced across all conversation types | about 8 h plugged in; can be stopped and resumed |
| `full` | NVIDIA GPU / Colab | all 4,146 examples × 2 epochs | about 1 h on a T4 |

### Scripts (Colab or any ≥12 GB GPU)

```bash
pip install -r requirements.txt -r AGENTIC_AI/requirements-finetune.txt
python AGENTIC_AI/finetune/build_sft_dataset.py      # verified on the real data: 1,812 train / 399 eval conversations
python AGENTIC_AI/finetune/train_lora.py --epochs 2   # LoRA r=16, all-linear, assistant-only loss
python AGENTIC_AI/finetune/eval_tool_calling.py --backend transformers \
       --model LiquidAI/LFM3-1.7B --adapter AGENTIC_AI/finetune/outputs/lfm3-pcos-lora --out ft.json
python AGENTIC_AI/finetune/eval_tool_calling.py --backend transformers --model LiquidAI/LFM3-1.7B --out base.json
```

Report `base.json` vs `ft.json` (tool-selection accuracy, argument exact-match, false-call rate)
as the agentic-AI result.

### Package for Ollama

```bash
git -c core.longpaths=true clone https://github.com/ggml-org/llama.cpp && pip install -r llama.cpp/requirements.txt
python llama.cpp/convert_hf_to_gguf.py AGENTIC_AI/finetune/outputs/lfm3-pcos-merged \
       --outfile AGENTIC_AI/finetune/outputs/lfm3-pcos-f16.gguf --outtype f16
llama.cpp/build/bin/llama-quantize AGENTIC_AI/finetune/outputs/lfm3-pcos-f16.gguf \
       AGENTIC_AI/finetune/outputs/lfm3-pcos-Q4_K_M.gguf Q4_K_M
ollama create pcos-lfm3 -f AGENTIC_AI/finetune/Modelfile
$env:PCOS_LLM_MODEL = "pcos-lfm3"; python WEBSITE/backend/server.py
```

Use a recent llama.cpp build: LFM3 support is new, and older converters reject the architecture.

## Personalisation (user profiles)

`profiles/sample_diya.json` is a fictional sample user. `src/profiles.py` turns a profile into a short block appended to the system prompt: name, goals, concerns, lifestyle, cycle log and reply preferences, plus guardrails. The profile is not a model input, so Aria must never say a profile detail changed the probability, and must call the result a screening estimate. Quick mode greets the user by name as well. Add more users by dropping another JSON file into `profiles/`.

## Safety design

* Every number in a reply must come from a tool result; the UI shows every tool call and its output.
* No medication or dosing advice; urgent symptoms trigger an "seek care now" reply (trained + prompted).
* Patient inputs live only in server memory for the chat session; MLOps logs record outcome fields only.
* Fine-tuning data is generated from the **train** split only, matching the project's leakage policy.

## Tests

```bash
python -m pytest AGENTIC_AI/tests WEBSITE/backend/tests      # artifact-free; runs in CI
```
