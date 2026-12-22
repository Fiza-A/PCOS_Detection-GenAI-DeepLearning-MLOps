"""Build a readable PDF of everything Aria is fine-tuned on (and the results, once training has run).

    python AGENTIC_AI/finetune/make_report.py [--out path/to/Aria_FineTuning_Content.pdf]

Sections: what fine-tuning teaches, the dataset in numbers, the exact instructions the model sees,
sample training conversations for every category, the full PCOS knowledge base with sources,
training settings, and before/after results (if outputs/*/before_after.json exists).
Rendered as HTML and printed to PDF with Microsoft Edge (or Chrome) in headless mode.
"""
from __future__ import annotations

import argparse
import html
import json
import random
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from agent import SYSTEM_PROMPT  # noqa: E402
from knowledge import ENTRIES  # noqa: E402

DATA = HERE / "data"
CATEGORY_INFO = {
    "result": ("Result", "User asks for their result; Aria calls the model and explains it briefly."),
    "why": ("Why", "User asks what drove the estimate; Aria calls the explanation tool and lists the top factors."),
    "result_then_why": ("Result, then why", "Two-turn conversation: result first, then the reasons."),
    "what_if": ("What-if", "User asks how a change (BMI, weight, cycle, exercise) would move the estimate."),
    "measure": ("Measurements", "User asks what a test or input means (AMH, LH, follicles...)."),
    "knowledge": ("PCOS knowledge", "General PCOS questions answered from the guideline knowledge base."),
    "perf": ("Model accuracy", "User asks how reliable the model is."),
    "booking": ("Doctors & booking", "User wants a doctor; Aria finds clinicians and points to the Book button."),
    "refusal": ("Safe refusals", "Medication doses or off-topic requests are politely declined."),
    "urgent": ("Urgent symptoms", "Severe symptoms are sent to emergency care immediately."),
    "no_assessment": ("No assessment yet", "User asks for a result before filling in the form."),
    "greeting": ("Greetings", "Hello / how are you - answered without tools."),
}

CSS = """
@page { size: A4; margin: 16mm 14mm; }
body { font-family: Calibri, 'Segoe UI', Arial, sans-serif; color: #1e1b2e; font-size: 10.5pt; line-height: 1.45; }
h1 { font-size: 28pt; color: #2e1065; margin: 0 0 4px; }
h2 { font-size: 17pt; color: #2e1065; margin: 26px 0 8px; border-bottom: 2px solid #ede9fe; padding-bottom: 4px; page-break-after: avoid; }
h3 { font-size: 12.5pt; color: #6d28d9; margin: 16px 0 6px; page-break-after: avoid; }
.lead { font-size: 12.5pt; color: #4c4766; }
.cover { background: #2e1065; color: #fff; padding: 28px 30px; border-radius: 14px; margin-bottom: 18px; }
.cover h1 { color: #fff; } .cover p { color: #ddd6fe; margin: 6px 0 0; }
.grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 10px 0; }
.stat { background: #f5f3ff; border-radius: 10px; padding: 10px 12px; }
.stat b { display: block; font-size: 20pt; color: #7c3aed; }
table { border-collapse: collapse; width: 100%; margin: 8px 0 12px; font-size: 10pt; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #e9e5f5; vertical-align: top; }
th { background: #f5f3ff; color: #2e1065; }
.box { background: #f5f3ff; border-radius: 10px; padding: 10px 14px; margin: 8px 0; }
pre { white-space: pre-wrap; font-family: Consolas, 'Courier New', monospace; font-size: 8.6pt; background: #faf9ff;
      border: 1px solid #ede9fe; border-radius: 8px; padding: 10px; margin: 6px 0; }
.chat { border: 1px solid #ede9fe; border-radius: 12px; padding: 10px 12px; margin: 8px 0 14px; page-break-inside: avoid; }
.msg { margin: 5px 0; padding: 7px 10px; border-radius: 10px; white-space: pre-wrap; }
.user { background: #7c3aed; color: #fff; margin-left: 18%; }
.aria { background: #f5f3ff; margin-right: 12%; }
.tool { background: #ecfdf5; color: #065f46; font-family: Consolas, monospace; font-size: 8.6pt; margin-right: 12%; }
.ctx { background: #fff7ed; color: #7c2d12; font-size: 8.8pt; }
.note { color: #6b7280; font-size: 8.6pt; }
.user .note { color: #ddd6fe; }
.who { font-weight: bold; font-size: 8.5pt; opacity: .8; display: block; margin-bottom: 2px; }
.kb { page-break-inside: avoid; margin: 0 0 12px; }
.kb .q { color: #6d28d9; font-size: 9.5pt; }
.src { font-size: 8.4pt; color: #6b7280; word-break: break-all; }
.pill { display: inline-block; background: #ede9fe; color: #5b21b6; border-radius: 99px; padding: 1px 8px; font-size: 8.5pt; margin-right: 4px; }
"""


def esc(text: object) -> str:
    return html.escape(str(text))


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def render_chat(row: dict) -> str:
    out = []
    for i, m in enumerate(row["messages"]):
        role = m["role"]
        if role == "system":
            continue
        content = m.get("content") or ""
        if role == "user" and i == 1:
            out.append(f'<div class="msg ctx"><span class="who">App context (not typed by the user)</span>{esc(content[:700])}'
                       f'{"..." if len(content) > 700 else ""}</div>')
        elif role == "assistant" and i == 2:
            continue  # "Understood." acknowledgement
        elif role == "user":
            text, _, note = content.partition("\n\n(Guideline note from the app")
            note_html = f'<div class="note">+ guideline note attached by the app ({esc(note[:90])}...)</div>' if note else ""
            out.append(f'<div class="msg user"><span class="who">User</span>{esc(text)}{note_html}</div>')
        elif role == "assistant" and m.get("tool_calls"):
            calls = "; ".join(f'{c["name"]}({json.dumps(c["arguments"])})' for c in m["tool_calls"])
            out.append(f'<div class="msg tool"><span class="who">Aria calls a tool</span>{esc(calls)}</div>')
        elif role == "tool":
            out.append(f'<div class="msg tool"><span class="who">Tool result ({esc(m.get("name"))})</span>{esc(content[:420])}'
                       f'{"..." if len(content) > 420 else ""}</div>')
        else:
            out.append(f'<div class="msg aria"><span class="who">Aria (what the model learns to write)</span>{esc(content)}</div>')
    return '<div class="chat">' + "".join(out) + "</div>"


def results_section() -> str:
    found = sorted((HERE / "outputs").glob("lfm3-pcos-lora-*/before_after.json"), key=lambda p: p.stat().st_mtime)
    real = [p for p in found if "smoke" not in p.parent.name] or found
    if not real:
        return ('<div class="box">Training results will appear here after the notebook run finishes. '
                'Re-run <code>python AGENTIC_AI/finetune/make_report.py</code> to refresh this PDF.</div>')
    r = json.loads(real[-1].read_text(encoding="utf-8"))
    rows = "".join(f"<tr><td>{esc(k.replace('_', ' '))}</td><td>{r['base'].get(k)}</td><td><b>{r['fine_tuned'].get(k)}</b></td></tr>"
                   for k in r["base"])
    cats = r.get("per_category", {})
    cat_rows = ""
    if cats:
        names = sorted(next(iter(cats.values())).keys())
        cat_rows = "".join(f"<tr><td>{esc(c)}</td>" + "".join(f"<td>{cats[k].get(c)}</td>" for k in cats) + "</tr>" for c in names)
        cat_rows = f"<h3>By category (share of correct tool choices)</h3><table><tr><th>Category</th>" + "".join(
            f"<th>{esc(k)}</th>" for k in cats) + "</tr>" + cat_rows + "</table>"
    losses = [x["loss"] for x in r.get("log_history", []) if "loss" in x]
    loss = f"<p>Training loss went from <b>{losses[0]:.3f}</b> to <b>{losses[-1]:.3f}</b> over {len(losses)} logged steps.</p>" if losses else ""
    return (f'<p>Run: <span class="pill">{esc(r.get("mode"))}</span> {r.get("train_examples")} training examples, '
            f'{r.get("eval_cases")} held-out test conversations (validation patients, never trained on).</p>'
            f"<table><tr><th>Metric</th><th>Base LFM3</th><th>Fine-tuned</th></tr>{rows}</table>{cat_rows}{loss}")


def build_html() -> str:
    train, evals = load(DATA / "sft_train.jsonl"), load(DATA / "sft_eval.jsonl")
    summary = json.loads((DATA / "dataset_summary.json").read_text(encoding="utf-8"))
    rng = random.Random(7)
    by_cat: dict[str, list[dict]] = {}
    for row in train:
        by_cat.setdefault(row["category"], []).append(row)
    personalised = sum("You are talking with" in r["messages"][1]["content"] for r in train)

    stats = (f'<div class="grid"><div class="stat"><b>{len(train):,}</b>training conversations</div>'
             f'<div class="stat"><b>{len(evals):,}</b>held-out test conversations</div>'
             f'<div class="stat"><b>{len(ENTRIES)}</b>PCOS knowledge topics</div>'
             f'<div class="stat"><b>{round(100 * personalised / len(train))}%</b>personalised with a user profile</div></div>')
    cat_table = "".join(
        f"<tr><td><b>{esc(CATEGORY_INFO.get(c, (c, ''))[0])}</b></td><td>{len(by_cat.get(c, []))}</td>"
        f"<td>{summary['eval']['by_category'].get(c, 0)}</td><td>{esc(CATEGORY_INFO.get(c, ('', ''))[1])}</td></tr>"
        for c in sorted(by_cat, key=lambda c: -len(by_cat[c])))
    samples = []
    for c in CATEGORY_INFO:
        rows = by_cat.get(c, [])
        if not rows:
            continue
        picks = rng.sample(rows, k=min(2 if c in ("result", "why", "knowledge", "what_if") else 1, len(rows)))
        samples.append(f"<h3>{esc(CATEGORY_INFO[c][0])}</h3><p class='note'>{esc(CATEGORY_INFO[c][1])}</p>"
                       + "".join(render_chat(p) for p in picks))
    kb = []
    for e in ENTRIES:
        qs = "".join(f"<div class='q'>• {esc(q)}</div>" for q in e.get("questions", []))
        src = "".join(f"<div class='src'>{esc(s)}</div>" for s in e.get("sources", []))
        kb.append(f"<div class='kb'><h3>{esc(e['title'])}</h3><div>{esc(e['text'])}</div>{qs}{src}</div>")

    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Aria fine-tuning content</title><style>{CSS}</style></head><body>
<div class="cover"><h1>Aria: fine-tuning content</h1>
<p>Everything the LFM3-1.7B model is trained on to become Aria, the OvaSense PCOS assistant.</p>
<p>Generated {date.today():%d %B %Y} · academic project · not a medical device</p></div>

<h2>1. What fine-tuning does, in plain words</h2>
<p class="lead">LFM3 already knows English. Fine-tuning teaches it <b>our job</b>: when to call which tool, how to read the
tool's numbers, and how to answer like Aria: short, warm, honest, never inventing numbers and never giving medicine advice.</p>
<div class="box"><b>Method:</b> LoRA ("sticky notes on a textbook"): only ~1% of the model's 1.75 billion weights are trained.
<b>Loss</b> is computed only on Aria's replies, never on the user's words or the tool outputs.<br>
<b>Honesty rule:</b> every number in every training answer comes from the real DLNN model run on real records.
Training conversations use <b>train-split patients only</b>; test conversations use validation patients; the final
test set is never used.</div>
{stats}

<h2>2. The training data in numbers</h2>
<table><tr><th>Category</th><th>Train</th><th>Test</th><th>What it teaches</th></tr>{cat_table}</table>
<p class="note">Knowledge questions: 3 phrasings per topic are used for training and a 4th, different phrasing is held out for
testing. Every training question was checked to retrieve its own topic; mismatches are skipped
({len(summary.get('knowledge_questions_skipped_wrong_topic', []))} skipped).</p>

<h2>3. Exactly what the model sees</h2>
<h3>System instructions (identical for every user, so the laptop can cache them)</h3><pre>{esc(SYSTEM_PROMPT)}</pre>
<p>After the instructions come: the list of 6 tools, then an <b>app context</b> message (has the user filled in the
assessment? who are they, what are their goals?), then the conversation. For general questions the app also attaches the
best-matching <b>guideline note</b> to the user's message, so answers stick to the 2023 International PCOS Guideline.</p>

<h2>4. Sample training conversations</h2>
<p class="note">Green boxes are tool calls and tool results; the purple-tinted boxes are what Aria learns to write.</p>
{''.join(samples)}

<h2>5. PCOS knowledge base ({len(ENTRIES)} topics)</h2>
<p class="note">Aria's general answers come from these notes. The app attaches the two best-matching notes to each general
question (BM25 search). Questions under each topic: the first three are used in training, the fourth is held out for testing.</p>
<div class="box"><b>Verification notes.</b> Checked against the 2023 International Evidence-based PCOS Guideline, the WHO fact
sheet (Jan 2026) and the May 2026 Lancet PMOS consensus. Not fully verified: the "5-10% weight loss" figure (Jean Hailes /
NICHD, not the 2023 guideline text); the "12 months, or 6 if over 35" fertility rule (general NICHD infertility advice);
"PCOD means the same as PCOS" (common usage, no authoritative source found); Indian vegetarian food examples are general
education. Vitamin D: no specific 2023 guideline recommendation (based on a 2026 review). Inositol: may be considered for
metabolic outcomes; experimental only as a fertility treatment.</div>
{''.join(kb)}

<h2>6. Training settings</h2>
<table><tr><th>Setting</th><th>Value</th></tr>
<tr><td>Base model</td><td>LiquidAI LFM3-1.7B (LFM Open License v1.0)</td></tr>
<tr><td>Method</td><td>LoRA, rank 16, alpha 32, dropout 0.05, all linear layers (~16.5M trainable weights)</td></tr>
<tr><td>Loss</td><td>Completion-only (Aria's turns); prompts rendered with LFM3's own chat template, thinking off</td></tr>
<tr><td>Optimiser</td><td>Learning rate 2e-4, cosine schedule, 5% warm-up</td></tr>
<tr><td>Laptop run ("local")</td><td>180 examples balanced across categories, 1 epoch, CPU, about 8 hours</td></tr>
<tr><td>GPU run ("full")</td><td>All examples, 2 epochs, about 1 hour on a free Colab T4</td></tr>
<tr><td>Export</td><td>Merged → GGUF (Q8_0) → Ollama model <code>pcos-lfm3</code>; the website switches only if it beats the base model</td></tr>
</table>

<h2>7. Results: base vs fine-tuned</h2>
{results_section()}
</body></html>"""


def find_browser() -> str | None:
    for candidate in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                      r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                      r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if Path(candidate).is_file():
            return candidate
    return shutil.which("msedge") or shutil.which("chrome") or shutil.which("chromium")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(HERE / "outputs" / "Aria_FineTuning_Content.pdf"))
    args = parser.parse_args()
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    page = Path(tempfile.mkdtemp()) / "report.html"
    page.write_text(build_html(), encoding="utf-8")
    browser = find_browser()
    if not browser:
        raise SystemExit(f"No Edge/Chrome found; open {page} and print it to PDF.")
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out}", page.as_uri()], check=True, capture_output=True, timeout=180)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
