"""Install the LoRA adapter trained on Colab (aria_lora_result.zip) into Ollama and the website.

    python AGENTIC_AI/finetune/install_colab_result.py path/to/aria_lora_result.zip

Steps: unzip -> merge the adapter into LFM3 (CPU, a few minutes) -> convert to GGUF (Q8_0) with llama.cpp
-> `ollama create pcos-lfm3` -> switch AGENTIC_AI/configs/agent.yaml to it ONLY if the fine-tune scored at least
as well as the base model -> refresh the fine-tuning PDF with the before/after results.
"""
from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "outputs"
ADAPTER = OUT / "lfm3-pcos-lora-full"
MERGED = OUT / "lfm3-pcos-merged-full"
GGUF = OUT / "lfm3-pcos-full-Q8_0.gguf"
LLAMA_CPP = OUT / "llama.cpp"
BASE_MODEL = "LiquidAI/LFM3-1.7B"
OLLAMA_NAME = "pcos-lfm3"


def run(cmd: list, **kw) -> None:
    print("$", " ".join(map(str, cmd)))
    subprocess.run(list(map(str, cmd)), check=True, **kw)


def main() -> None:
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_file():
        raise SystemExit(__doc__)
    shutil.rmtree(ADAPTER, ignore_errors=True)
    ADAPTER.mkdir(parents=True)
    zipfile.ZipFile(sys.argv[1]).extractall(ADAPTER)
    report = json.loads((ADAPTER / "before_after.json").read_text(encoding="utf-8"))
    base, tuned = report["base"], report["fine_tuned"]
    print(f"Base LFM3:  {base}\nFine-tuned: {tuned}")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("Merging the adapter into LFM3...")
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(model, str(ADAPTER)).merge_and_unload()
    merged.save_pretrained(str(MERGED), safe_serialization=True)
    AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(str(MERGED))
    del model, merged
    gc.collect()

    if not LLAMA_CPP.exists():
        run(["git", "-c", "core.longpaths=true", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", LLAMA_CPP])
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", LLAMA_CPP / "gguf-py"])
    run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece", "protobuf"])
    run([sys.executable, LLAMA_CPP / "convert_hf_to_gguf.py", MERGED, "--outtype", "q8_0", "--outfile", GGUF])

    modelfile = OUT / "Modelfile.full"
    modelfile.write_text(f"FROM {GGUF.name}\nPARAMETER temperature 0.2\nPARAMETER num_ctx 8192\n", encoding="utf-8")
    ollama = shutil.which("ollama") or str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe")
    run([ollama, "create", OLLAMA_NAME, "-f", modelfile.name], cwd=OUT)

    improved = tuned["tool_selection_accuracy"] >= base["tool_selection_accuracy"]
    cfg = ROOT / "AGENTIC_AI" / "configs" / "agent.yaml"
    if improved:
        text = cfg.read_text(encoding="utf-8")
        cfg.write_text(re.sub(r"(?m)^(  model: ).*$", rf"\g<1>{OLLAMA_NAME}", text, count=1), encoding="utf-8")
        print(f"Website now uses {OLLAMA_NAME}. Restart: .venv\\Scripts\\python WEBSITE\\backend\\server.py")
    else:
        print("The fine-tune did not beat the base model, so the website keeps the base LFM3.")

    pdf = ROOT.parent / "Aria_FineTuning_Content.pdf"
    run([sys.executable, HERE / "make_report.py", "--out", pdf])
    print("Done.")


if __name__ == "__main__":
    main()
