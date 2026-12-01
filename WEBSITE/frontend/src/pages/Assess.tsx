import clsx from "clsx";
import {
  ArrowLeft, ArrowRight, CalendarHeart, Check, ClipboardCheck, FlaskConical, Info, Loader2, RotateCcw, Ruler, ScanLine, Sparkles, Square, UserRound, Wand2,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, type Feature, type Schema } from "../lib/api";
import { isFilled, useStore } from "../lib/store";
import { Button, Card, Notice, PageHeader, Skeleton } from "../components/ui";

const ICONS: Record<string, typeof UserRound> = {
  profile: UserRound, cycle: CalendarHeart, symptoms: Sparkles, body: Ruler, labs: FlaskConical, ultrasound: ScanLine, review: ClipboardCheck,
};
const BLURB: Record<string, string> = {
  profile: "Basic details and vital signs.",
  cycle: "Your menstrual pattern is one of the key signs doctors look at.",
  symptoms: "Common signs linked to hormone levels and lifestyle.",
  body: "Waist and hip measurements help describe how weight is distributed.",
  labs: "Copy these from a recent blood test report if you have one. Skip anything you don't have.",
  ultrasound: "Only if you've had a pelvic ultrasound. Otherwise leave these blank.",
};

/**
 * Demo patient used by the "Demo fill" button, keyed by trimmed column name.
 * Auto-calculated fields (BMI, waist:hip, FSH/LH) are left out and fill themselves.
 */
const DEMO: Record<string, string> = {
  "Age (yrs)": "27", "Weight (Kg)": "68", "Height(Cm)": "158", "Blood Group": "15",
  "Pulse rate(bpm)": "76", "RR (breaths/min)": "18", "Hb(g/dl)": "11.6",
  "Cycle(R/I)": "4", "Cycle length(days)": "6", "Marraige Status (Yrs)": "4", "Pregnant(Y/N)": "0", "No. of abortions": "0",
  "Weight gain(Y/N)": "1", "hair growth(Y/N)": "1", "Skin darkening (Y/N)": "1", "Hair loss(Y/N)": "0",
  "Pimples(Y/N)": "1", "Fast food (Y/N)": "1.0", "Reg.Exercise(Y/N)": "0",
  "Hip(inch)": "40", "Waist(inch)": "35", "BP _Systolic (mmHg)": "120", "BP _Diastolic (mmHg)": "80",
  "I   beta-HCG(mIU/mL)": "1.99", "II    beta-HCG(mIU/mL)": "1.99", "FSH(mIU/mL)": "5.2", "LH(mIU/mL)": "2.9",
  "TSH (mIU/L)": "2.4", "AMH(ng/mL)": "8.9", "PRL(ng/mL)": "22", "Vit D3 (ng/mL)": "18", "PRG(ng/mL)": "0.4", "RBS(mg/dl)": "102",
  "Follicle No. (L)": "14", "Follicle No. (R)": "15", "Avg. F size (L) (mm)": "16", "Avg. F size (R) (mm)": "17", "Endometrium (mm)": "8.8",
};

const sleep = (ms: number) => new Promise((r) => window.setTimeout(r, ms));

function displayValue(f: Feature, value: string, schema: Schema) {
  const options = schema.categories[f.column];
  if (options) return options.find((o) => o.value === value)?.label ?? value;
  return f.unit && f.unit !== "count" ? `${value} ${f.unit}` : value;
}

function Field({ f, schema, highlight = false }: { f: Feature; schema: Schema; highlight?: boolean }) {
  const { values, setValue } = useStore();
  const [showInfo, setShowInfo] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (highlight) box.current?.scrollIntoView({ block: "center", behavior: "smooth" });
  }, [highlight]);
  const value = values[f.column] ?? "";
  const options = schema.categories[f.column];
  const id = `f-${f.alias}`;
  const invalid = !options && value !== "" && !Number.isFinite(Number(value));

  let control;
  if (options && options.length <= 3) {
    const choices = [...options.filter((o) => o.label !== "Irregular (code 5)"), { value: "", label: "Not sure" }];
    control = (
      <div role="radiogroup" aria-labelledby={`${id}-label`} className="flex flex-wrap gap-2">
        {choices.map((o) => {
          const active = value === o.value;
          return (
            <button
              key={o.label}
              type="button"
              role="radio"
              aria-checked={active}
              onClick={() => setValue(f.column, o.value)}
              className={clsx(
                "rounded-full border px-4 py-2 text-sm font-semibold transition",
                active
                  ? o.value === ""
                    ? "border-ink-3 bg-surface-2 text-ink"
                    : "border-brand-600 bg-brand-600 text-white shadow-md shadow-brand-600/25 dark:border-brand-500 dark:bg-brand-500"
                  : "border-line bg-surface text-ink-2 hover:border-brand-300 hover:text-ink",
              )}
            >
              {active && o.value !== "" && <Check size={14} className="-ml-1 mr-1 inline" />}
              {o.label}
            </button>
          );
        })}
      </div>
    );
  } else if (options) {
    control = (
      <div role="radiogroup" aria-labelledby={`${id}-label`} className="flex flex-wrap gap-2">
        {[...options, { value: "", label: "Not sure" }].map((o) => (
          <button
            key={o.label}
            type="button"
            role="radio"
            aria-checked={value === o.value}
            onClick={() => setValue(f.column, o.value)}
            className={clsx(
              "min-w-12 rounded-xl border px-3 py-2 text-sm font-semibold transition",
              value === o.value ? "border-brand-600 bg-brand-600 text-white dark:border-brand-500 dark:bg-brand-500" : "border-line bg-surface text-ink-2 hover:border-brand-300",
            )}
          >
            {o.label}
          </button>
        ))}
      </div>
    );
  } else {
    control = (
      <div
        className={clsx(
          "flex items-center rounded-2xl border bg-surface transition focus-within:border-brand-500 focus-within:ring-4 focus-within:ring-brand-500/15",
          invalid ? "border-rose-400" : "border-line",
        )}
      >
        <input
          id={id}
          type="number"
          inputMode="decimal"
          step="any"
          value={value}
          placeholder="Unknown"
          onChange={(e) => setValue(f.column, e.target.value)}
          aria-invalid={invalid}
          className="w-full min-w-0 bg-transparent px-4 py-3 text-base text-ink outline-none placeholder:text-ink-3"
        />
        {f.unit && f.unit !== "count" && <span className="shrink-0 pr-4 text-sm text-ink-3">{f.unit}</span>}
      </div>
    );
  }

  return (
    <div
      ref={box}
      className={clsx(
        "-m-2 rounded-2xl p-2 transition-colors duration-300",
        options && "sm:col-span-2",
        highlight && "bg-brand-50 ring-2 ring-brand-400/60 dark:bg-brand-500/10",
      )}
    >
      <div className="mb-2 flex items-center gap-2">
        <label id={`${id}-label`} htmlFor={options ? undefined : id} className="text-sm font-semibold text-ink">
          {f.label}
        </label>
        {f.derived_from.length > 0 && (
          <span className="rounded-md bg-teal-100 px-1.5 py-0.5 text-[10px] font-bold uppercase tracking-wide text-teal-700 dark:bg-teal-500/15 dark:text-teal-300" title="Calculated automatically; you can type over it">
            auto
          </span>
        )}
        <button
          type="button"
          onClick={() => setShowInfo((s) => !s)}
          aria-expanded={showInfo}
          aria-label={`What is ${f.label}?`}
          className="ml-auto rounded-full p-1 text-ink-3 transition hover:bg-surface-2 hover:text-brand-600"
        >
          <Info size={15} />
        </button>
      </div>
      {control}
      <AnimatePresence>
        {showInfo && (
          <motion.p initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: "auto" }} exit={{ opacity: 0, height: 0 }} className="overflow-hidden pt-2 text-xs leading-relaxed text-ink-2">
            {f.description}
          </motion.p>
        )}
      </AnimatePresence>
      {invalid && <p className="pt-1.5 text-xs font-medium text-rose-600">Enter a number.</p>}
    </div>
  );
}

export default function Assess() {
  const { catalog, catalogError, values, setValue, clearValues, setResult, sessionId, setSessionId } = useStore();
  const [step, setStep] = useState(0);
  const [direction, setDirection] = useState(1);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [demoField, setDemoField] = useState<string | null>(null);
  const [demoRunning, setDemoRunning] = useState(false);
  const demoCancel = useRef(false);
  const navigate = useNavigate();

  // Stop a running demo if the page is left.
  useEffect(() => () => { demoCancel.current = true; }, []);

  const steps = useMemo(() => {
    if (!catalog) return [];
    return [
      ...catalog.sections.map((s) => ({ ...s, features: catalog.features.filter((f) => f.section === s.id) })),
      { id: "review", title: "Review & submit", features: [] as Feature[] },
    ];
  }, [catalog]);

  if (catalogError) return <Shell><Notice tone="error">Couldn't reach the server: {catalogError}</Notice></Shell>;
  if (!catalog) return <Shell><Skeleton className="h-[560px]" /></Shell>;
  if (!catalog.schema) {
    return (
      <Shell>
        <Notice tone="error">
          <div>
            <strong>The prediction model isn't loaded on the server.</strong> Run the GENAI and DLNN pipelines first (see the README).
            <div className="mt-1 font-mono text-xs opacity-80">{catalog.schema_error}</div>
          </div>
        </Notice>
      </Shell>
    );
  }
  const schema = catalog.schema;
  const total = catalog.features.length;
  const answered = catalog.features.filter((f) => isFilled(values[f.column])).length;
  const current = steps[step];
  const last = step === steps.length - 1;
  const go = (i: number) => {
    setDirection(i > step ? 1 : -1);
    setStep(i);
    setError(null);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  /** Walk through every step and fill each field one after another with the demo patient. */
  const runDemo = async () => {
    if (demoRunning) {
      demoCancel.current = true;
      return;
    }
    if (answered > 0 && !confirm("Demo fill replaces your current answers. Continue?")) return;
    demoCancel.current = false;
    setDemoRunning(true);
    setError(null);
    clearValues();
    const stopped = () => demoCancel.current;
    try {
      for (let i = 0; i < steps.length - 1; i++) {
        setDirection(1);
        setStep(i);
        await sleep(i === 0 && step === 0 ? 150 : 550); // let the step slide in
        for (const f of steps[i].features) {
          if (stopped()) return;
          const v = DEMO[f.column.trim()];
          if (v === undefined || f.derived_from.length > 0) continue;
          setDemoField(f.column);
          await sleep(180);
          if (schema.categories[f.column]) {
            setValue(f.column, v);
          } else {
            for (let k = 1; k <= v.length; k++) {
              if (stopped()) return;
              setValue(f.column, v.slice(0, k));
              await sleep(55);
            }
          }
          await sleep(220);
        }
      }
      if (stopped()) return;
      setDemoField(null);
      setStep(steps.length - 1);
      window.scrollTo({ top: 0, behavior: "smooth" });
    } finally {
      setDemoField(null);
      setDemoRunning(false);
    }
  };

  const submit = async () => {
    setSubmitting(true);
    setError(null);
    try {
      const features = Object.fromEntries(Object.entries(values).filter(([, v]) => isFilled(v)));
      const result = await api.predict(features, sessionId);
      setResult(result);
      setSessionId(result.session_id);
      navigate("/result");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Shell>
      <div className="grid gap-6 lg:grid-cols-[280px_1fr]">
        {/* Step navigation */}
        <aside className="min-w-0 lg:sticky lg:top-24 lg:self-start">
          <Card className="p-4">
            <div className="flex items-center justify-between px-1 text-sm">
              <span className="font-semibold text-ink">{answered} of {total} answered</span>
              <span className="text-ink-3">{Math.round((answered / total) * 100)}%</span>
            </div>
            <div className="mx-1 mt-2 h-2 overflow-hidden rounded-full bg-surface-2">
              <motion.div className="h-full rounded-full bg-gradient-to-r from-brand-500 to-teal-500" animate={{ width: `${(answered / total) * 100}%` }} />
            </div>
            <Button
              variant="secondary"
              onClick={runDemo}
              className="mt-4 w-full"
              title="Fill every field with a sample patient, one after another"
            >
              {demoRunning ? <><Square size={14} /> Stop demo</> : <><Wand2 size={15} /> Demo fill</>}
            </Button>
            <ol className="mt-4 flex gap-1 overflow-x-auto pb-1 lg:flex-col lg:overflow-visible lg:pb-0">
              {steps.map((s, i) => {
                const Icon = ICONS[s.id] ?? ClipboardCheck;
                const done = s.features.length > 0 && s.features.every((f) => isFilled(values[f.column]));
                const count = s.features.filter((f) => isFilled(values[f.column])).length;
                return (
                  <li key={s.id} className="shrink-0">
                    <button
                      type="button"
                      onClick={() => go(i)}
                      disabled={demoRunning}
                      aria-current={i === step ? "step" : undefined}
                      className={clsx(
                        "flex w-full items-center gap-3 rounded-2xl px-2.5 py-2.5 text-left text-sm transition",
                        i === step ? "bg-brand-50 font-semibold text-ink dark:bg-brand-500/15" : "text-ink-2 hover:bg-surface-2",
                      )}
                    >
                      <span
                        className={clsx(
                          "grid h-9 w-9 shrink-0 place-items-center rounded-xl transition",
                          i === step ? "bg-brand-600 text-white shadow-md shadow-brand-600/30 dark:bg-brand-500" : done ? "bg-teal-100 text-teal-700 dark:bg-teal-500/15 dark:text-teal-300" : "bg-surface-2 text-ink-3",
                        )}
                      >
                        {done && i !== step ? <Check size={16} /> : <Icon size={16} />}
                      </span>
                      <span className="hidden flex-1 lg:block">{s.title}</span>
                      {s.features.length > 0 && <span className="hidden text-xs text-ink-3 lg:block">{count}/{s.features.length}</span>}
                    </button>
                  </li>
                );
              })}
            </ol>
          </Card>
        </aside>

        {/* Step body */}
        <Card className="min-w-0 overflow-hidden p-5 sm:p-8">
          <AnimatePresence mode="wait" custom={direction}>
            <motion.div
              key={current.id}
              custom={direction}
              initial={{ opacity: 0, x: direction * 24 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: direction * -24 }}
              transition={{ duration: 0.22 }}
            >
              <div className="text-xs font-bold uppercase tracking-widest text-ink-3">Step {step + 1} of {steps.length}</div>
              <h2 className="mt-1 text-2xl font-extrabold tracking-tight text-ink">{current.title}</h2>
              {current.id === "review" ? (
                <Review steps={steps.slice(0, -1)} schema={schema} onEdit={go} />
              ) : (
                <>
                  <p className="mt-1 text-sm text-ink-2">{BLURB[current.id]}</p>
                  <div className="mt-7 grid gap-x-6 gap-y-6 sm:grid-cols-2">
                    {current.features.map((f) => (
                      <Field key={f.column} f={f} schema={schema} highlight={demoField === f.column} />
                    ))}
                  </div>
                </>
              )}
            </motion.div>
          </AnimatePresence>

          {error && <Notice tone="error" className="mt-6">{error}</Notice>}

          <div className="mt-8 flex flex-wrap items-center gap-3 border-t border-line pt-6">
            <Button variant="ghost" onClick={() => go(step - 1)} disabled={step === 0 || demoRunning}>
              <ArrowLeft size={16} /> Back
            </Button>
            <Button
              variant="ghost"
              className="text-ink-3"
              disabled={demoRunning}
              onClick={() => {
                if (confirm("Clear all answers?")) {
                  clearValues();
                  go(0);
                }
              }}
            >
              <RotateCcw size={15} /> Clear
            </Button>
            <div className="ml-auto flex gap-3">
              {!last && (
                <Button variant="secondary" onClick={() => go(steps.length - 1)} disabled={demoRunning}>
                  Review
                </Button>
              )}
              {last ? (
                <Button onClick={submit} disabled={submitting || demoRunning} className="px-6">
                  {submitting ? <Loader2 size={16} className="animate-spin" /> : null}
                  {submitting ? "Analysing…" : "Get my result"} {!submitting && <ArrowRight size={16} />}
                </Button>
              ) : (
                <Button onClick={() => go(step + 1)} disabled={demoRunning}>
                  Next <ArrowRight size={16} />
                </Button>
              )}
            </div>
          </div>
        </Card>
      </div>
    </Shell>
  );
}

function Review({ steps, schema, onEdit }: { steps: { id: string; title: string; features: Feature[] }[]; schema: Schema; onEdit: (i: number) => void }) {
  const { values } = useStore();
  return (
    <div className="mt-2">
      <p className="text-sm text-ink-2">Blank answers are filled with typical values from the training data. More answers give a more personal estimate.</p>
      <div className="mt-6 space-y-6">
        {steps.map((s, i) => (
          <section key={s.id}>
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-ink">{s.title}</h3>
              <button type="button" onClick={() => onEdit(i)} className="text-xs font-semibold text-brand-600 hover:underline dark:text-brand-300">
                Edit
              </button>
            </div>
            <dl className="mt-2 grid gap-x-8 sm:grid-cols-2">
              {s.features.map((f) => (
                <div key={f.column} className="flex justify-between gap-4 border-b border-dashed border-line py-2 text-sm">
                  <dt className="text-ink-2">{f.label}</dt>
                  {isFilled(values[f.column]) ? (
                    <dd className="text-right font-semibold text-ink">{displayValue(f, values[f.column], schema)}</dd>
                  ) : (
                    <dd className="text-right italic text-ink-3">typical value</dd>
                  )}
                </div>
              ))}
            </dl>
          </section>
        ))}
      </div>
    </div>
  );
}

function Shell({ children }: { children: React.ReactNode }) {
  return (
    <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6 sm:py-14">
      <PageHeader eyebrow="Assessment" title="Tell us about your health">
        Every question is optional. Skip anything you don't know and the model uses a typical value from its training data.
      </PageHeader>
      {children}
    </div>
  );
}
