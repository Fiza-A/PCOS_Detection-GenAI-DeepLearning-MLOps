import clsx from "clsx";
import { AlertTriangle, CheckCircle2, CircleDashed } from "lucide-react";
import { useEffect, useState } from "react";
import { api, type Interval, type ModelCard, type Research as ResearchData } from "../lib/api";
import { Card, Notice, PageHeader, Skeleton } from "../components/ui";

const f3 = (v: number | null | undefined) => (v == null ? "—" : v.toFixed(3));
const p1 = (v: number) => `${(v * 100).toFixed(1)}%`;

function Section({ title, sub, children }: { title: string; sub?: string; children: React.ReactNode }) {
  return (
    <section className="mt-12">
      <h2 className="text-2xl font-extrabold tracking-tight text-ink">{title}</h2>
      {sub && <p className="mt-1 max-w-3xl text-sm leading-relaxed text-ink-2">{sub}</p>}
      <div className="mt-5">{children}</div>
    </section>
  );
}

/** Horizontal interval plot on a shared 0.5–1.0 scale (point = mean, line = interval). */
function IntervalRow({ label, iv, min = 0.5, max = 1, highlight }: { label: string; iv: Interval; min?: number; max?: number; highlight?: boolean }) {
  const x = (v: number) => `${((Math.min(Math.max(v, min), max) - min) / (max - min)) * 100}%`;
  return (
    <div className="grid grid-cols-[minmax(0,140px)_1fr_auto] items-center gap-3 py-2 sm:grid-cols-[230px_1fr_150px]" title={`${label}: ${f3(iv.mean)} (${f3(iv.low)}–${f3(iv.high)})`}>
      <span className={clsx("truncate text-sm", highlight ? "font-bold text-ink" : "text-ink-2")}>{label}</span>
      <div className="relative h-5" aria-hidden="true">
        <span className="absolute inset-y-[9px] left-0 right-0 rounded bg-surface-2" />
        <span className={clsx("absolute inset-y-[8px] rounded", highlight ? "bg-brand-400" : "bg-ink-3 opacity-60")} style={{ left: x(iv.low), width: `calc(${x(iv.high)} - ${x(iv.low)})` }} />
        <span className={clsx("absolute top-1 h-3 w-3 -translate-x-1/2 rounded-full ring-2 ring-[var(--surface)]", highlight ? "bg-brand-600" : "bg-ink-2")} style={{ left: x(iv.mean) }} />
      </div>
      <span className="text-right font-mono text-xs tabular-nums text-ink-2">
        {f3(iv.mean)} <span className="hidden text-ink-3 sm:inline">[{f3(iv.low)}–{f3(iv.high)}]</span>
      </span>
    </div>
  );
}

export default function Research() {
  const [card, setCard] = useState<ModelCard | null>(null);
  const [research, setResearch] = useState<ResearchData | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api.model().then(setCard).catch((e: Error) => setError(e.message));
    api.research().then(setResearch).catch(() => setResearch({ available: false }));
  }, []);

  const m = card?.test_metrics;
  const cm = card?.confusion_matrix;
  const tiles = m
    ? [
        { k: "Sensitivity", v: m.recall, d: "PCOS cases correctly flagged" },
        { k: "Specificity", v: m.specificity, d: "Non-PCOS correctly cleared" },
        { k: "Precision", v: m.precision, d: "Flagged cases that were PCOS" },
        { k: "ROC-AUC", v: m.roc_auc, d: "Ranking quality across thresholds" },
        { k: "Accuracy", v: m.accuracy, d: "All test predictions" },
        { k: "F1 score", v: m.f1, d: "Balance of precision and recall" },
      ]
    : [];
  const boot = Object.fromEntries((research?.bootstrap ?? []).map((b) => [b.metric, b]));

  return (
    <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6 sm:py-14">
      <PageHeader eyebrow="Research" title="How well does the model work?">
        Results from a single evaluation on 82 held-out patients the model never saw during training, plus robustness experiments run without touching that test set again.
      </PageHeader>

      {error && <Notice tone="error">{error}</Notice>}
      {!card && !error && <Skeleton className="h-64" />}
      {card && !m && <Notice>The evaluation report isn't available on this server yet. Run the DLNN pipeline to populate this page.</Notice>}

      {m && (
        <div className="grid grid-cols-2 gap-4 md:grid-cols-3">
          {tiles.map((t) => {
            const ci = boot[t.k === "Sensitivity" ? "recall" : t.k === "ROC-AUC" ? "roc_auc" : t.k === "F1 score" ? "f1" : t.k.toLowerCase()];
            return (
              <Card key={t.k} className="p-5">
                <div className="text-sm font-semibold text-ink-2">{t.k}</div>
                <div className="mt-1 text-3xl font-extrabold tracking-tight text-ink sm:text-4xl">{p1(t.v)}</div>
                <div className="mt-1 text-xs text-ink-3">{t.d}</div>
                {ci && <div className="mt-2 font-mono text-[11px] text-ink-3">95% CI {p1(ci.low)}–{p1(ci.high)}</div>}
              </Card>
            );
          })}
        </div>
      )}

      {card && (
        <div className="mt-6 grid gap-6 lg:grid-cols-2">
          <Card className="p-6">
            <h3 className="text-lg font-bold text-ink">Confusion matrix</h3>
            <p className="text-sm text-ink-2">82 test patients at the fixed 50% threshold.</p>
            {cm ? (
              <div className="mt-5 grid grid-cols-[auto_1fr_1fr] gap-2 text-sm" role="table" aria-label="Confusion matrix">
                <div />
                <div className="text-center text-xs font-semibold text-ink-3">Predicted: no PCOS</div>
                <div className="text-center text-xs font-semibold text-ink-3">Predicted: PCOS</div>
                {[
                  ["Actual: no PCOS", [cm.TN, "true negatives", true], [cm.FP, "false positives", false]],
                  ["Actual: PCOS", [cm.FN, "missed cases", false], [cm.TP, "true positives", true]],
                ].map(([label, ...cells]) => (
                  <div key={label as string} className="contents" role="row">
                    <div className="flex items-center pr-2 text-xs font-semibold text-ink-3" role="rowheader">{label as string}</div>
                    {(cells as [number, string, boolean][]).map(([n, d, ok]) => (
                      <div key={d} role="cell" className={clsx("rounded-2xl border p-4 text-center", ok ? "border-teal-300/50 bg-teal-50 dark:border-teal-500/25 dark:bg-teal-500/10" : "border-line bg-surface-2")}>
                        <div className="text-3xl font-extrabold text-ink">{n}</div>
                        <div className="text-xs text-ink-2">{d}</div>
                      </div>
                    ))}
                  </div>
                ))}
              </div>
            ) : (
              <p className="mt-4 text-sm text-ink-3">Not available.</p>
            )}
          </Card>
          <Card className="p-6">
            <h3 className="text-lg font-bold text-ink">Architecture</h3>
            <div className="mt-5 flex flex-wrap items-center gap-2" aria-label="Layers: 58 inputs, 128, 64, 32, 1 output">
              {[["58", "inputs"], ["128", "ReLU·BN·Drop"], ["64", "ReLU·BN·Drop"], ["32", "ReLU"], ["1", "sigmoid"]].map(([n, d], i) => (
                <div key={i} className="flex items-center gap-2">
                  {i > 0 && <span className="text-ink-3">→</span>}
                  <div className="rounded-2xl bg-brand-100 px-3 py-2.5 text-center dark:bg-brand-500/15">
                    <div className="font-extrabold text-brand-700 dark:text-brand-200">{n}</div>
                    <div className="text-[10px] font-medium text-ink-2">{d}</div>
                  </div>
                </div>
              ))}
            </div>
            <p className="mt-5 text-sm leading-relaxed text-ink-2">
              {card.parameters.toLocaleString()} parameters · Adam · class-weighted BCE · early stopping on validation loss
              {card.best_epoch ? ` (best epoch ${card.best_epoch} of ${card.epochs_run})` : ""}. The 41 answers become 58 inputs after scaling and one-hot encoding.
            </p>
            {card.registry && (
              <div className="mt-4 flex flex-wrap gap-2 text-xs">
                <span className="rounded-full bg-surface-2 px-3 py-1 font-semibold text-ink-2">MLOps quality gate: {card.registry.quality_gate ?? "—"}</span>
                <span className="rounded-full bg-surface-2 px-3 py-1 font-semibold text-ink-2">Registered versions: {card.registry.registered_models}</span>
              </div>
            )}
          </Card>
        </div>
      )}

      {research === null && <Skeleton className="mt-10 h-64" />}
      {research && !research.available && (
        <Notice className="mt-10">Robustness experiments haven't been run on this server yet: <code className="font-mono">python DLNN/src/experiments.py</code></Notice>
      )}

      {research?.baselines && (
        <Section title="Does deep learning beat simpler models?" sub="Repeated stratified 5×5 cross-validation on the 459 training and validation patients (the test set is not used). Dot = mean ROC-AUC; bar = middle 95% of the 25 folds.">
          <Card className="p-6">
            {research.baselines.map((b) => (
              <IntervalRow key={b.model} label={b.model} iv={b.roc_auc} highlight={b.model.startsWith("DLNN")} />
            ))}
            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-line text-left text-xs text-ink-3">
                    <th className="py-2 font-semibold">Model</th><th className="py-2 text-right font-semibold">ROC-AUC</th><th className="py-2 text-right font-semibold">Recall</th><th className="py-2 text-right font-semibold">F1</th><th className="py-2 text-right font-semibold">Brier ↓</th>
                  </tr>
                </thead>
                <tbody>
                  {research.baselines.map((b) => (
                    <tr key={b.model} className="border-b border-line last:border-0">
                      <td className="py-2 font-medium text-ink">{b.model}</td>
                      {[b.roc_auc, b.recall, b.f1, b.brier].map((iv, i) => (
                        <td key={i} className="py-2 text-right font-mono text-xs tabular-nums text-ink-2">{f3(iv.mean)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </Section>
      )}

      {research?.ablation && (
        <Section title="Is the model just re-learning the diagnosis?" sub="Some inputs (follicle counts, cycle pattern) are part of how doctors diagnose PCOS. Removing them shows how much the model depends on them. Same cross-validation protocol, DLNN architecture.">
          <Card className="p-6">
            {research.ablation.map((a, i) => (
              <div key={a.feature_set}>
                <IntervalRow label={a.feature_set} iv={a.roc_auc} highlight={i === 0} />
                {a.removed.length > 0 && <p className="-mt-1 mb-2 pl-1 text-xs text-ink-3 sm:pl-[242px]">removed: {a.removed.join(", ")}</p>}
              </div>
            ))}
          </Card>
        </Section>
      )}

      <div className="grid gap-6 lg:grid-cols-2">
        {research?.calibration && (
          <Section title="Can the probabilities be trusted?" sub="Calibration on the 82 test predictions: when the model says 70%, about 70% should have PCOS.">
            <Card className="p-6">
              <CalibrationPlot bins={research.calibration.bins} />
              <div className="mt-4 flex flex-wrap gap-4 text-sm">
                <span className="text-ink-2">Brier score <strong className="font-mono text-ink">{f3(research.calibration.brier)}</strong></span>
                <span className="text-ink-2">Expected calibration error <strong className="font-mono text-ink">{f3(research.calibration.ece)}</strong></span>
              </div>
            </Card>
          </Section>
        )}
        {(research?.tstr || card?.genai_generators) && (
          <Section title="Is the synthetic data useful?" sub="Train on synthetic, test on real (TSTR): the DLNN is trained on each data source and scored on the real validation patients.">
            <Card className="p-6">
              {research?.tstr && (
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-line text-left text-xs text-ink-3">
                      <th className="py-2 font-semibold">Trained on</th><th className="py-2 text-right font-semibold">ROC-AUC</th><th className="py-2 text-right font-semibold">Recall</th><th className="py-2 text-right font-semibold">F1</th>
                    </tr>
                  </thead>
                  <tbody>
                    {research.tstr.map((t) => (
                      <tr key={t.training_data} className="border-b border-line last:border-0">
                        <td className="py-2 font-medium text-ink">{t.training_data}</td>
                        <td className="py-2 text-right font-mono text-xs text-ink-2">{f3(t.roc_auc)}</td>
                        <td className="py-2 text-right font-mono text-xs text-ink-2">{f3(t.recall)}</td>
                        <td className="py-2 text-right font-mono text-xs text-ink-2">{f3(t.f1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
              {card?.genai_generators && (
                <div className="mt-5 grid gap-3 sm:grid-cols-2">
                  {Object.entries(card.genai_generators).map(([k, g]) => (
                    <div key={k} className="rounded-2xl border border-line p-4">
                      <div className="flex items-center justify-between">
                        <span className="font-bold text-ink">{k}</span>
                        <span className="inline-flex items-center gap-1 text-xs font-semibold text-amber-700 dark:text-amber-300">
                          {g.status === "APPROVED" ? <CheckCircle2 size={13} /> : g.status === "REVIEW_REQUIRED" ? <CircleDashed size={13} /> : <AlertTriangle size={13} />}
                          {g.status === "REVIEW_REQUIRED" ? "Needs review" : g.status}
                        </span>
                      </div>
                      <dl className="mt-2 space-y-1 text-xs text-ink-2">
                        <div className="flex justify-between"><dt>Numeric fidelity</dt><dd className="font-mono">{f3(g.numerical_fidelity)}</dd></div>
                        <div className="flex justify-between"><dt>Categorical fidelity</dt><dd className="font-mono">{f3(g.categorical_fidelity)}</dd></div>
                        <div className="flex justify-between"><dt>Association fidelity</dt><dd className="font-mono">{f3(g.association_fidelity)}</dd></div>
                      </dl>
                    </div>
                  ))}
                </div>
              )}
            </Card>
          </Section>
        )}
      </div>

      {(research?.notes?.length || card?.limitations.length) && (
        <Section title="Limitations">
          <Card className="p-6">
            <ul className="list-disc space-y-2 pl-5 text-sm leading-relaxed text-ink-2">
              {[...(card?.limitations ?? []), ...(research?.notes ?? [])].map((l) => (
                <li key={l}>{l}</li>
              ))}
            </ul>
          </Card>
        </Section>
      )}
    </div>
  );
}

function CalibrationPlot({ bins }: { bins: { mean_predicted: number; fraction_positive: number; count: number }[] }) {
  const S = 220, P = 28;
  const sx = (v: number) => P + v * (S - P * 1.5);
  const sy = (v: number) => S - P - v * (S - P * 1.5);
  return (
    <svg viewBox={`0 0 ${S} ${S}`} className="mx-auto w-full max-w-[300px]" role="img" aria-label="Reliability diagram">
      {[0, 0.5, 1].map((t) => (
        <g key={t}>
          <line x1={sx(0)} x2={sx(1)} y1={sy(t)} y2={sy(t)} stroke="var(--line)" />
          <text x={P - 6} y={sy(t) + 3} fontSize="9" textAnchor="end" fill="var(--ink-3)">{t}</text>
          <text x={sx(t)} y={S - P + 14} fontSize="9" textAnchor="middle" fill="var(--ink-3)">{t}</text>
        </g>
      ))}
      <line x1={sx(0)} y1={sy(0)} x2={sx(1)} y2={sy(1)} stroke="var(--ink-3)" strokeDasharray="4 4" />
      <polyline fill="none" stroke="var(--color-brand-500)" strokeWidth="2" points={bins.map((b) => `${sx(b.mean_predicted)},${sy(b.fraction_positive)}`).join(" ")} />
      {bins.map((b, i) => (
        <circle key={i} cx={sx(b.mean_predicted)} cy={sy(b.fraction_positive)} r={4 + Math.sqrt(b.count)} fill="var(--color-brand-500)" fillOpacity="0.25" stroke="var(--color-brand-600)" strokeWidth="1.5">
          <title>{`Predicted ${(b.mean_predicted * 100).toFixed(0)}% → observed ${(b.fraction_positive * 100).toFixed(0)}% (${b.count} patients)`}</title>
        </circle>
      ))}
      <text x={sx(0.5)} y={S - 2} fontSize="9" textAnchor="middle" fill="var(--ink-2)">predicted probability</text>
      <text x={8} y={sy(0.5)} fontSize="9" textAnchor="middle" fill="var(--ink-2)" transform={`rotate(-90 8 ${sy(0.5)})`}>observed rate</text>
    </svg>
  );
}
