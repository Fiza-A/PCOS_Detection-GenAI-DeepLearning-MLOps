import clsx from "clsx";
import { AlertTriangle, ArrowRight, CalendarPlus, CheckCircle2, ClipboardList, Pencil, Printer, Stethoscope } from "lucide-react";
import { motion } from "motion/react";
import { pct } from "../lib/api";
import { useStore } from "../lib/store";
import { Button, Card, LinkButton, Notice, PageHeader } from "../components/ui";
import { FactorChart, Gauge } from "../components/Charts";

export default function Result() {
  const { result, openBooking } = useStore();
  if (!result) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-20 text-center sm:px-6">
        <ClipboardList className="mx-auto text-ink-3" size={40} />
        <h1 className="mt-4 text-2xl font-extrabold text-ink">No assessment yet</h1>
        <p className="mt-2 text-ink-2">Complete the questionnaire to see your result here.</p>
        <LinkButton to="/assess" className="mt-6">
          Start assessment <ArrowRight size={16} />
        </LinkButton>
      </div>
    );
  }
  const pos = result.predicted_label === 1;
  const exp = result.explanation;
  const next = pos
    ? [
        { t: "Book a doctor's appointment", d: "A gynaecologist or endocrinologist can confirm or rule out PCOS. Bring these answers with you." },
        { t: "Expect a few simple checks", d: "Diagnosis usually involves your cycle history, a blood test for androgens and sometimes an ultrasound." },
        { t: "Other causes get ruled out first", d: "Thyroid problems and high prolactin can look similar and are normally tested for first." },
      ]
    : [
        { t: "A low estimate isn't a clean bill of health", d: "Especially if you skipped questions: blanks are filled with typical values." },
        { t: "Symptoms still matter", d: "Irregular periods, excess hair growth, persistent acne or trouble conceiving are worth raising with a doctor." },
        { t: "Explore what-ifs", d: "Ask the assistant which answers would change the estimate most." },
      ];

  return (
    <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6 sm:py-14">
      <PageHeader eyebrow="Your result" title="Assessment summary" />

      <Card className="grid items-center gap-8 p-6 sm:p-8 md:grid-cols-[340px_1fr]">
        <Gauge probability={result.probability} threshold={result.threshold} />
        <div>
          <motion.span
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.6 }}
            className={clsx(
              "inline-flex items-center gap-2 rounded-full px-4 py-1.5 text-sm font-bold",
              pos ? "bg-rose-100 text-rose-800 dark:bg-rose-500/15 dark:text-rose-200" : "bg-emerald-100 text-emerald-800 dark:bg-emerald-500/15 dark:text-emerald-200",
            )}
          >
            {pos ? <AlertTriangle size={16} /> : <CheckCircle2 size={16} />}
            {pos ? "Model indicates PCOS is likely" : "Model indicates PCOS is unlikely"}
          </motion.span>
          <p className="mt-4 text-lg leading-relaxed text-ink">
            The model estimates a <strong>{pct(result.probability)}</strong> probability of PCOS. Anything at or above <strong>{pct(result.threshold, 0)}</strong> is labelled
            "likely". A typical profile from the training data scores <strong>{pct(exp.baseline_probability)}</strong>.
          </p>
          <p className="mt-3 text-sm text-ink-3">
            Based on {result.inputs_provided} of 41 answers
            {result.inputs_imputed.length > 0 && `; ${result.inputs_imputed.length} blanks were filled with typical values`}. This is a screening estimate from a research model, not a diagnosis.
          </p>
          <div className="no-print mt-6 flex flex-wrap gap-3">
            <LinkButton to="/assistant">
              Talk to Aria <ArrowRight size={16} />
            </LinkButton>
            <Button variant="secondary" onClick={() => openBooking()}>
              <CalendarPlus size={15} /> Book a doctor
            </Button>
            <LinkButton to="/assess" variant="secondary">
              <Pencil size={15} /> Edit answers
            </LinkButton>
            <Button variant="ghost" onClick={() => window.print()}>
              <Printer size={15} /> Print
            </Button>
          </div>
        </div>
      </Card>

      <div className="mt-6 grid gap-6 lg:grid-cols-[1.25fr_1fr]">
        <Card className="p-6 sm:p-8">
          <h2 className="text-xl font-extrabold tracking-tight text-ink">What drove this estimate</h2>
          <p className="mt-1 mb-5 text-sm text-ink-2">
            Change in probability (percentage points) from each answer, compared with a typical training profile. Computed with integrated gradients on the network.
          </p>
          <FactorChart factors={exp.top_factors} />
        </Card>
        <Card className="p-6 sm:p-8">
          <h2 className="flex items-center gap-2 text-xl font-extrabold tracking-tight text-ink">
            <Stethoscope size={20} className="text-brand-600 dark:text-brand-300" /> What to do next
          </h2>
          <ol className="mt-5 space-y-5">
            {next.map((n, i) => (
              <li key={n.t} className="flex gap-4">
                <span className="grid h-8 w-8 shrink-0 place-items-center rounded-full bg-brand-100 text-sm font-bold text-brand-700 dark:bg-brand-500/20 dark:text-brand-200">{i + 1}</span>
                <div>
                  <div className="font-semibold text-ink">{n.t}</div>
                  <p className="mt-0.5 text-sm leading-relaxed text-ink-2">{n.d}</p>
                </div>
              </li>
            ))}
          </ol>
          <Button className="mt-6 w-full" onClick={() => openBooking()}>
            <CalendarPlus size={16} /> Book a consultation
          </Button>
          <Notice className="mt-4">
            These factors show what the model relies on, not what causes PCOS. The model was trained on 378 records from one dataset and hasn't been clinically validated.
          </Notice>
        </Card>
      </div>
    </div>
  );
}
