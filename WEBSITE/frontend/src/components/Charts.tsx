import { ArrowDown, ArrowUp } from "lucide-react";
import { motion } from "motion/react";
import { useState } from "react";
import { pct, type Factor } from "../lib/api";

/** Semicircle gauge: probability arc with a tick at the model's decision threshold. */
export function Gauge({ probability, threshold }: { probability: number; threshold: number }) {
  const r = 100;
  const len = Math.PI * r;
  const angle = Math.PI * (1 - threshold);
  const tx = 120 + Math.cos(angle) * r;
  const ty = 120 - Math.sin(angle) * r;
  const high = probability >= threshold;
  return (
    <svg viewBox="0 -28 240 178" className="mx-auto w-full max-w-[320px]" role="img" aria-label={`Predicted probability ${pct(probability)}, threshold ${pct(threshold, 0)}`}>
      <defs>
        <linearGradient id="gauge-grad" x1="0" x2="1">
          <stop offset="0%" stopColor="#8549f2" />
          <stop offset="100%" stopColor={high ? "#db2777" : "#0d9488"} />
        </linearGradient>
      </defs>
      <path d="M20 120 A100 100 0 0 1 220 120" fill="none" stroke="var(--surface-2)" strokeWidth="18" strokeLinecap="round" />
      <motion.path
        d="M20 120 A100 100 0 0 1 220 120"
        fill="none"
        stroke="url(#gauge-grad)"
        strokeWidth="18"
        strokeLinecap="round"
        strokeDasharray={len}
        initial={{ strokeDashoffset: len }}
        animate={{ strokeDashoffset: len * (1 - probability) }}
        transition={{ duration: 1.2, ease: [0.2, 0.8, 0.2, 1] }}
      />
      <line x1={tx} y1={ty - 15} x2={tx} y2={ty + 15} stroke="var(--ink)" strokeWidth="2" />
      <text x={tx} y={ty - 20} textAnchor="middle" fontSize="11" fill="var(--ink-2)">
        threshold {pct(threshold, 0)}
      </text>
      <text x="120" y="108" textAnchor="middle" fontSize="42" fontWeight="800" fill="var(--ink)">
        {pct(probability)}
      </text>
      <text x="120" y="134" textAnchor="middle" fontSize="12" fill="var(--ink-2)">
        predicted probability
      </text>
    </svg>
  );
}

const fmtValue = (f: Factor) => (f.imputed ? "not provided" : `${f.value}${f.unit && f.unit !== "count" ? ` ${f.unit}` : ""}`);

/** Diverging bars: red (right) raises the estimate, blue (left) lowers it, in percentage points. */
export function FactorChart({ factors }: { factors: Factor[] }) {
  const [hover, setHover] = useState<{ f: Factor; x: number; y: number } | null>(null);
  const max = Math.max(...factors.map((f) => Math.abs(f.contribution)), 1e-9);
  return (
    <div className="relative">
      <div className="mb-3 flex flex-wrap gap-4 text-xs font-medium text-ink-2">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-3 w-3 rounded-[3px] bg-raise" /> <ArrowUp size={12} /> raises the estimate
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-3 w-3 rounded-[3px] bg-lower" /> <ArrowDown size={12} /> lowers the estimate
        </span>
      </div>
      <ul className="space-y-1">
        {factors.map((f, i) => {
          const up = f.contribution > 0;
          const width = (Math.abs(f.contribution) / max) * 50;
          const tiny = Math.abs(f.contribution) < 0.0005;
          const label = `${f.label}: ${fmtValue(f)}. ${tiny ? "No meaningful effect" : `${up ? "Raises" : "Lowers"} the estimate by ${Math.abs(f.contribution * 100).toFixed(1)} points`}.`;
          return (
            <li
              key={f.column}
              tabIndex={0}
              aria-label={label}
              onMouseMove={(e) => setHover({ f, x: e.clientX, y: e.clientY })}
              onMouseLeave={() => setHover(null)}
              onFocus={(e) => {
                const r = e.currentTarget.getBoundingClientRect();
                setHover({ f, x: r.left + r.width / 2, y: r.top });
              }}
              onBlur={() => setHover(null)}
              className="grid grid-cols-[minmax(0,1fr)_64px] items-center gap-x-3 gap-y-1 rounded-xl px-2 py-2 outline-none transition hover:bg-surface-2 focus-visible:bg-surface-2 sm:grid-cols-[minmax(120px,1fr)_2fr_64px]"
            >
              <div className="min-w-0">
                <div className="truncate text-sm font-semibold text-ink">{f.label}</div>
                <div className="truncate text-xs text-ink-3">
                  {fmtValue(f)}
                  {f.imputed && " · typical value used"}
                </div>
              </div>
              <div className="relative order-last col-span-2 h-4 sm:order-none sm:col-span-1" aria-hidden="true">
                <span className="absolute inset-y-[-4px] left-1/2 w-px bg-[var(--line)]" />
                <motion.span
                  className={up ? "absolute left-1/2 top-0.5 h-3 rounded-r-[4px] bg-raise" : "absolute right-1/2 top-0.5 h-3 rounded-l-[4px] bg-lower"}
                  initial={{ width: 0 }}
                  animate={{ width: `${width}%` }}
                  transition={{ duration: 0.7, delay: 0.15 + i * 0.05, ease: "easeOut" }}
                />
              </div>
              <div className="text-right font-mono text-xs tabular-nums text-ink-2">
                {tiny ? "≈ 0" : `${up ? "+" : "−"}${Math.abs(f.contribution * 100).toFixed(1)}`}
              </div>
            </li>
          );
        })}
      </ul>
      {hover && (
        <div
          role="tooltip"
          className="pointer-events-none fixed z-50 max-w-64 rounded-xl bg-ink px-3 py-2 text-xs leading-relaxed text-[var(--bg)] shadow-xl"
          style={{ left: Math.min(hover.x + 14, window.innerWidth - 270), top: Math.max(8, hover.y - 64) }}
        >
          <strong>{hover.f.label}</strong> · {fmtValue(hover.f)}
          <br />
          {Math.abs(hover.f.contribution) < 0.0005
            ? "No meaningful effect on the estimate"
            : `${hover.f.contribution > 0 ? "Raises" : "Lowers"} the estimate by ${Math.abs(hover.f.contribution * 100).toFixed(1)} percentage points`}
        </div>
      )}
    </div>
  );
}
