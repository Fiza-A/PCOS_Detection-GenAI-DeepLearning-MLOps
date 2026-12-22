"""LoRA fine-tune LFM3-1.7B on the project's tool-calling SFT data (single GPU).

Runs comfortably on a free Colab T4 (16 GB) or any >=12 GB GPU. CPU training is
not practical.

Each conversation is expanded into prompt/completion pairs - one per assistant
turn - rendered with the model's OWN chat template, so loss is computed only on
what the assistant says (tool calls + answers), never on system/user/tool text.

    pip install -r AGENTIC_AI/requirements-finetune.txt
    python AGENTIC_AI/finetune/build_sft_dataset.py          # needs the DL artifacts
    python AGENTIC_AI/finetune/train_lora.py --epochs 2
    python AGENTIC_AI/finetune/train_lora.py --merge-only     # merge adapter -> full model folder
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from llm_backends import TransformersBackend  # noqa: E402  (static helper only; no model load)

DEFAULT_BASE = "LiquidAI/LFM3-1.7B"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def to_prompt_completion(rows: list[dict[str, Any]], tokenizer: Any) -> tuple[list[dict[str, str]], int]:
    pairs, skipped = [], 0
    for row in rows:
        messages = TransformersBackend.to_template_messages(row["messages"])
        for i, message in enumerate(messages):
            if message["role"] != "assistant" or (i <= 2 and message.get("content") == "Understood."):  # skip app-context ack
                continue
            # enable_thinking=False: train the same no-reasoning mode the agent uses at inference.
            prompt = tokenizer.apply_chat_template(messages[:i], tools=row["tools"], add_generation_prompt=True,
                                                   tokenize=False, enable_thinking=False)
            full = tokenizer.apply_chat_template(messages[: i + 1], tools=row["tools"], tokenize=False, enable_thinking=False)
            if not full.startswith(prompt):
                skipped += 1  # template is not prefix-stable for this turn; skip rather than mis-mask
                continue
            pairs.append({"prompt": prompt, "completion": full[len(prompt):]})
    return pairs, skipped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=DEFAULT_BASE)
    parser.add_argument("--train", default=str(HERE / "data" / "sft_train.jsonl"))
    parser.add_argument("--eval", default=str(HERE / "data" / "sft_eval.jsonl"))
    parser.add_argument("--output", default=str(HERE / "outputs" / "lfm3-pcos-lora"))
    parser.add_argument("--merged-output", default=str(HERE / "outputs" / "lfm3-pcos-merged"))
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=3072)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16 if torch.cuda.is_available() else torch.float32

    if not args.merge_only:
        train_pairs, skipped_train = to_prompt_completion(load_jsonl(Path(args.train)), tokenizer)
        eval_pairs, skipped_eval = to_prompt_completion(load_jsonl(Path(args.eval)), tokenizer)
        print(f"train pairs: {len(train_pairs)} (skipped {skipped_train}) | eval pairs: {len(eval_pairs)} (skipped {skipped_eval})")

        model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype, trust_remote_code=True)
        config = SFTConfig(
            output_dir=args.output,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=0.05,  # transformers 5: a float < 1 is a ratio of total steps
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            gradient_checkpointing=True,
            max_length=args.max_length,
            completion_only_loss=True,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            logging_steps=10,
            bf16=bf16,
            fp16=torch.cuda.is_available() and not bf16,
            seed=args.seed,
            report_to="none",
        )
        lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                          target_modules="all-linear", task_type="CAUSAL_LM")
        trainer = SFTTrainer(
            model=model, args=config, peft_config=lora, processing_class=tokenizer,
            train_dataset=Dataset.from_list(train_pairs), eval_dataset=Dataset.from_list(eval_pairs),
        )
        trainer.train()
        trainer.save_model(args.output)
        tokenizer.save_pretrained(args.output)
        metrics = trainer.evaluate()
        Path(args.output, "final_eval.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(json.dumps(metrics, indent=2))
        del trainer, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    base = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype, trust_remote_code=True)
    merged = PeftModel.from_pretrained(base, args.output).merge_and_unload()
    merged.save_pretrained(args.merged_output, safe_serialization=True)
    tokenizer.save_pretrained(args.merged_output)
    print(f"Merged model saved to {args.merged_output}")
    print("Next: convert to GGUF with llama.cpp (see AGENTIC_AI/README.md) and `ollama create pcos-lfm3 -f Modelfile`.")


if __name__ == "__main__":
    main()
