import { ArrowRight, Bot, CalendarPlus, Mic, BrainCircuit, ClipboardList, LineChart, MessageSquareText, ShieldCheck, Sparkles, Workflow } from "lucide-react";
import { motion } from "motion/react";
import { useEffect, useState } from "react";
import { api, type ModelCard } from "../lib/api";
import { useStore } from "../lib/store";
import { Card, Eyebrow, LinkButton, StatusPill } from "../components/ui";
import AriaAvatar from "../components/AriaAvatar";

const fade = { initial: { opacity: 0, y: 16 }, whileInView: { opacity: 1, y: 0 }, viewport: { once: true, margin: "-60px" }, transition: { duration: 0.5 } };

const MODULES = [
  { icon: Sparkles, title: "Generative AI", tag: "CTGAN · TVAE", text: "Two generators learn to synthesise realistic patient records. They are scored on fidelity, diversity and privacy before anything downstream may use them.", color: "from-fuchsia-500 to-pink-500" },
  { icon: BrainCircuit, title: "Deep learning", tag: "PyTorch DLNN", text: "A 4-layer neural network trained on real records only, with early stopping, and evaluated exactly once on a held-out test set.", color: "from-brand-500 to-indigo-500" },
  { icon: Workflow, title: "MLOps", tag: "Lineage · Registry", text: "Hash-versioned datasets, experiment tracking, a quality gate, a model registry and privacy-safe prediction monitoring.", color: "from-sky-500 to-cyan-500" },
  { icon: Bot, title: "Agentic AI", tag: "LFM3 1.7B", text: "A fine-tuned small language model that calls the project's tools to explain results, test what-ifs and answer questions.", color: "from-teal-500 to-emerald-500" },
];

const STEPS = [
  { icon: ClipboardList, title: "Answer what you know", text: "41 optional questions about your cycle, symptoms, measurements and lab results. Unknown answers use typical values." },
  { icon: LineChart, title: "See what drove it", text: "Get a probability and a breakdown of which answers pushed it up or down, computed from the network itself." },
  { icon: MessageSquareText, title: "Ask the assistant", text: "Ask follow-up questions in plain language. Every number it gives comes from a tool call you can inspect." },
];

function PreviewCard() {
  const bars = [
    { label: "Cycle pattern", value: "Irregular", w: 88, up: true },
    { label: "Follicles · right", value: "14", w: 64, up: true },
    { label: "AMH", value: "7.1 ng/mL", w: 38, up: true },
    { label: "Regular exercise", value: "Yes", w: 22, up: false },
  ];
  return (
    <div className="relative mx-auto w-full max-w-md">
      <div className="absolute -inset-6 rounded-[2.5rem] bg-gradient-to-br from-brand-500/25 via-fuchsia-500/15 to-teal-400/20 blur-2xl" aria-hidden="true" />
      <Card className="relative p-6">
        <div className="flex items-center justify-between">
          <span className="text-xs font-bold uppercase tracking-widest text-ink-3">Example result</span>
          <StatusPill tone="neutral">illustration</StatusPill>
        </div>
        <div className="mt-4 flex items-end gap-4">
          <div className="text-5xl font-extrabold tracking-tight text-ink">72%</div>
          <div className="pb-2 text-sm text-ink-2">predicted probability</div>
        </div>
        <div className="mt-3 h-2.5 overflow-hidden rounded-full bg-surface-2">
          <motion.div className="h-full rounded-full bg-gradient-to-r from-brand-500 to-pink-500" initial={{ width: 0 }} animate={{ width: "72%" }} transition={{ duration: 1.2, delay: 0.3 }} />
        </div>
        <div className="mt-6 space-y-3">
          {bars.map((b, i) => (
            <div key={b.label} className="grid grid-cols-[1fr_1.2fr] items-center gap-3">
              <div>
                <div className="text-sm font-semibold text-ink">{b.label}</div>
                <div className="text-xs text-ink-3">{b.value}</div>
              </div>
              <div className="relative h-3">
                <span className="absolute inset-y-[-3px] left-1/2 w-px bg-[var(--line)]" />
                <motion.span
                  className={b.up ? "absolute left-1/2 h-3 rounded-r bg-raise" : "absolute right-1/2 h-3 rounded-l bg-lower"}
                  initial={{ width: 0 }}
                  animate={{ width: `${b.w / 2}%` }}
                  transition={{ duration: 0.8, delay: 0.5 + i * 0.1 }}
                />
              </div>
            </div>
          ))}
        </div>
      </Card>
      <motion.div
        className="card absolute -bottom-16 -left-6 hidden max-w-[230px] p-3 sm:block"
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 1.1 }}
      >
        <div className="flex items-start gap-2">
          <span className="grid h-7 w-7 shrink-0 place-items-center rounded-full bg-gradient-to-br from-teal-500 to-brand-500 text-white">
            <Bot size={14} />
          </span>
          <p className="text-xs leading-relaxed text-ink-2">
            Your cycle pattern had the largest effect. Want to see what changes if…
          </p>
        </div>
      </motion.div>
    </div>
  );
}

export default function Home() {
  const { health, openBooking } = useStore();
  const [card, setCard] = useState<ModelCard | null>(null);
  useEffect(() => {
    api.model().then(setCard).catch(() => setCard(null));
  }, []);
  const m = card?.test_metrics;
  const stats = [
    { label: "Test ROC-AUC", value: m ? m.roc_auc.toFixed(2) : "—" },
    { label: "Sensitivity", value: m ? `${Math.round(m.recall * 100)}%` : "—" },
    { label: "Patient records", value: "541" },
    { label: "Inputs explained", value: "41" },
  ];
  const assistantOk = health?.assistant.reachable && health.assistant.model_present !== false;

  return (
    <>
      <section className="relative overflow-hidden">
        <div className="mesh absolute inset-0" aria-hidden="true" />
        <div className="grid-bg absolute inset-0 opacity-60" aria-hidden="true" />
        <div className="relative mx-auto grid max-w-6xl items-center gap-14 px-4 pb-20 pt-14 sm:px-6 lg:grid-cols-[1.1fr_0.9fr] lg:pt-24">
          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6 }}>
            <div className="mb-6 flex flex-wrap gap-2">
              <StatusPill tone={health?.model.available ? "ok" : health ? "off" : "neutral"}>
                {health?.model.available ? "Prediction model online" : health ? "Prediction model offline" : "Connecting…"}
              </StatusPill>
              <StatusPill tone={assistantOk ? "ok" : health ? "warn" : "neutral"}>{assistantOk ? "LFM3 assistant online" : "LFM3 assistant offline"}</StatusPill>
            </div>
            <h1 className="text-4xl font-extrabold leading-[1.05] tracking-tight text-ink sm:text-6xl">
              PCOS screening you can <span className="text-gradient">actually understand</span>
            </h1>
            <p className="mt-6 max-w-xl text-lg leading-relaxed text-ink-2">
              A deep-learning model estimates your PCOS probability, shows exactly which answers drove it, and an AI assistant built on Liquid AI's LFM3 answers your follow-up questions.
            </p>
            <div className="mt-8 flex flex-wrap gap-3">
              <LinkButton to="/assess" className="px-6 py-3 text-base">
                Start free assessment <ArrowRight size={18} />
              </LinkButton>
              <LinkButton to="/research" variant="secondary" className="px-6 py-3 text-base">
                See the research
              </LinkButton>
            </div>
            <p className="mt-5 flex items-center gap-2 text-sm text-ink-3">
              <ShieldCheck size={16} /> About 5 minutes. Answers stay in your browser tab and are never stored.
            </p>
          </motion.div>
          <motion.div initial={{ opacity: 0, scale: 0.96 }} animate={{ opacity: 1, scale: 1 }} transition={{ duration: 0.7, delay: 0.15 }}>
            <PreviewCard />
          </motion.div>
        </div>
      </section>

      <section className="border-y border-line bg-surface">
        <dl className="mx-auto grid max-w-6xl grid-cols-2 gap-6 px-4 py-8 sm:px-6 md:grid-cols-4">
          {stats.map((s) => (
            <div key={s.label} className="text-center md:text-left">
              <dt className="text-sm font-medium text-ink-3">{s.label}</dt>
              <dd className="mt-1 text-3xl font-extrabold tracking-tight text-ink">{s.value}</dd>
            </div>
          ))}
        </dl>
      </section>

      <section className="mx-auto max-w-6xl px-4 py-20 sm:px-6">
        <motion.div {...fade} className="max-w-2xl">
          <Eyebrow>How it works</Eyebrow>
          <h2 className="mt-2 text-3xl font-extrabold tracking-tight text-ink sm:text-4xl">Three steps, no jargon</h2>
        </motion.div>
        <div className="mt-10 grid gap-5 md:grid-cols-3">
          {STEPS.map((s, i) => (
            <motion.div key={s.title} {...fade} transition={{ duration: 0.5, delay: i * 0.1 }}>
              <Card className="h-full p-6">
                <div className="flex items-center gap-3">
                  <span className="grid h-11 w-11 place-items-center rounded-2xl bg-brand-100 text-brand-700 dark:bg-brand-500/20 dark:text-brand-200">
                    <s.icon size={20} />
                  </span>
                  <span className="text-sm font-bold text-ink-3">Step {i + 1}</span>
                </div>
                <h3 className="mt-5 text-lg font-bold text-ink">{s.title}</h3>
                <p className="mt-2 text-sm leading-relaxed text-ink-2">{s.text}</p>
              </Card>
            </motion.div>
          ))}
        </div>
      </section>


      <section className="mx-auto max-w-6xl px-4 py-20 sm:px-6">
        <div className="grid items-center gap-12 lg:grid-cols-[0.9fr_1.1fr]">
          <motion.div {...fade} className="relative mx-auto">
            <div className="absolute -inset-10 rounded-full bg-gradient-to-br from-brand-400/30 via-fuchsia-400/20 to-teal-300/25 blur-3xl" aria-hidden="true" />
            <AriaAvatar size={300} className="relative" />
          </motion.div>
          <motion.div {...fade}>
            <Eyebrow>Meet Aria</Eyebrow>
            <h2 className="mt-2 text-3xl font-extrabold tracking-tight text-ink sm:text-4xl">Talk it through, out loud</h2>
            <p className="mt-4 text-lg leading-relaxed text-ink-2">
              Aria is the project's AI assistant, built on Liquid AI's LFM3. Press "Start talking" and have a real spoken conversation: she listens, runs the model, explains your result in plain words and answers back in a natural voice.
            </p>
            <ul className="mt-6 space-y-3 text-sm text-ink-2">
              {[
                "Hands-free voice conversation, right in your browser. Nothing to install.",
                "Explains which of your answers mattered, and tries what-ifs on request.",
                "Never guesses: every number comes from a tool call you can inspect.",
                "Helps you book a gynaecologist, endocrinologist, dietitian and more.",
              ].map((t) => (
                <li key={t} className="flex gap-3">
                  <span className="mt-1.5 h-2 w-2 shrink-0 rounded-full bg-gradient-to-br from-brand-500 to-teal-500" />
                  {t}
                </li>
              ))}
            </ul>
            <div className="mt-8 flex flex-wrap gap-3">
              <LinkButton to="/assistant">
                <Mic size={17} /> Talk to Aria
              </LinkButton>
              <button type="button" onClick={() => openBooking()} className="inline-flex items-center justify-center gap-2 rounded-full border border-line bg-surface px-5 py-2.5 text-sm font-semibold text-ink transition hover:bg-surface-2">
                <CalendarPlus size={16} /> Book a consultation
              </button>
              <LinkButton to="/profile" variant="ghost">
                Try a sample user (Diya) <ArrowRight size={16} />
              </LinkButton>
            </div>
          </motion.div>
        </div>
      </section>

      <section className="bg-surface-2/60 border-y border-line">
        <div className="mx-auto max-w-6xl px-4 py-20 sm:px-6">
          <motion.div {...fade} className="max-w-2xl">
            <Eyebrow>Under the hood</Eyebrow>
            <h2 className="mt-2 text-3xl font-extrabold tracking-tight text-ink sm:text-4xl">Four modules, one pipeline</h2>
            <p className="mt-3 text-lg text-ink-2">Each module is independent and reproducible: same seed, same splits, verified by hash.</p>
          </motion.div>
          <div className="mt-10 grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
            {MODULES.map((mod, i) => (
              <motion.div key={mod.title} {...fade} transition={{ duration: 0.5, delay: i * 0.08 }}>
                <Card className="group h-full p-6 transition hover:-translate-y-1">
                  <span className={`grid h-12 w-12 place-items-center rounded-2xl bg-gradient-to-br ${mod.color} text-white shadow-lg`}>
                    <mod.icon size={22} />
                  </span>
                  <div className="mt-5 text-xs font-bold uppercase tracking-wider text-ink-3">0{i + 1} · {mod.tag}</div>
                  <h3 className="mt-1 text-lg font-bold text-ink">{mod.title}</h3>
                  <p className="mt-2 text-sm leading-relaxed text-ink-2">{mod.text}</p>
                </Card>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      <section className="mx-auto max-w-6xl px-4 py-20 sm:px-6">
        <motion.div {...fade} className="relative overflow-hidden rounded-[2rem] bg-gradient-to-br from-brand-700 via-brand-600 to-fuchsia-600 px-6 py-14 text-center text-white sm:px-12">
          <div className="absolute -right-16 -top-16 h-64 w-64 rounded-full bg-white/10 blur-2xl" aria-hidden="true" />
          <h2 className="relative text-3xl font-extrabold tracking-tight sm:text-4xl">Ready to see your estimate?</h2>
          <p className="relative mx-auto mt-3 max-w-xl text-white/85">
            Every question is optional. It's a screening aid for a conversation with your doctor, not a diagnosis.
          </p>
          <div className="relative mt-8 flex justify-center">
            <LinkButton to="/assess" variant="secondary" className="border-transparent px-6 py-3 text-base">
              Start assessment <ArrowRight size={18} />
            </LinkButton>
          </div>
        </motion.div>
      </section>
    </>
  );
}
