import clsx from "clsx";
import { ArrowUp, CalendarPlus, ChevronDown, Mic, MicOff, Square, Wrench } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useRef, useState } from "react";
import type { ToolTrace } from "../lib/api";
import type { useAria } from "../lib/aria";
import { useStore } from "../lib/store";
import { voiceSupport } from "../lib/voice";
import AriaAvatar from "./AriaAvatar";

type Aria = ReturnType<typeof useAria>;

function TraceView({ trace }: { trace: ToolTrace[] }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="mt-2.5 border-t border-line pt-2.5">
      <div className="flex flex-wrap items-center gap-1.5">
        {trace.map((t, i) => (
          <span key={i} className="inline-flex items-center gap-1 rounded-md bg-teal-100 px-1.5 py-0.5 font-mono text-[10.5px] font-medium text-teal-800 dark:bg-teal-500/15 dark:text-teal-200">
            <Wrench size={10} /> {t.tool}
          </span>
        ))}
        <button type="button" onClick={() => setOpen((o) => !o)} aria-expanded={open} className="inline-flex items-center gap-0.5 text-[11px] font-semibold text-ink-3 hover:text-ink">
          {open ? "Hide" : "Show"} details <ChevronDown size={12} className={clsx("transition", open && "rotate-180")} />
        </button>
      </div>
      <AnimatePresence>
        {open && (
          <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }} className="overflow-hidden">
            {trace.map((t, i) => (
              <pre key={i} className="mt-2 max-h-52 overflow-auto rounded-xl border border-line bg-surface p-2.5 font-mono text-[10.5px] leading-relaxed text-ink-2">
                <span className="text-brand-600 dark:text-brand-300">{t.tool}</span>({JSON.stringify(t.arguments)}){"\n"}→ {JSON.stringify(t.result, null, 2)}
              </pre>
            ))}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

export function ChatThread({ aria, greeting, compact = false, suggestions = [] }: { aria: Aria; greeting: string; compact?: boolean; suggestions?: string[] }) {
  const { openBooking } = useStore();
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    end.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [aria.messages, aria.busy, aria.voice.interim]);

  return (
    <div className={clsx("flex-1 space-y-3.5 overflow-y-auto", compact ? "px-3 py-4" : "px-4 py-5 sm:px-5")} aria-live="polite">
      <Bubble role="assistant" text={greeting} />
      {aria.messages.length === 0 && suggestions.length > 0 && (
        <div className="flex flex-wrap gap-2 pl-9">
          {suggestions.map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => aria.send(s)}
              className="rounded-full border border-line bg-surface px-3 py-1.5 text-xs font-medium text-ink-2 transition hover:border-brand-400 hover:text-ink"
            >
              {s}
            </button>
          ))}
        </div>
      )}
      {aria.messages.map((m, i) => (
        <Bubble key={i} role={m.role} text={m.text} error={m.error}>
          {m.trace && m.trace.length > 0 && <TraceView trace={m.trace} />}
          {m.actions?.includes("open_booking") && (
            <button
              type="button"
              onClick={() => openBooking()}
              className="mt-3 inline-flex items-center gap-1.5 rounded-full bg-brand-600 px-3.5 py-1.5 text-xs font-bold text-white shadow-md shadow-brand-600/25 transition hover:bg-brand-700 dark:bg-brand-500"
            >
              <CalendarPlus size={14} /> Book consultation
            </button>
          )}
        </Bubble>
      ))}
      {aria.voice.interim && (
        <div className="flex justify-end">
          <div className="max-w-[85%] rounded-3xl rounded-br-lg border border-dashed border-brand-400 px-4 py-2.5 text-sm italic text-ink-2">{aria.voice.interim}…</div>
        </div>
      )}
      {aria.busy && (
        <div className="flex items-center gap-2 pl-1" aria-label="Aria is thinking">
          <AriaAvatar size={28} mood="thinking" ring={false} />
          <div className="flex gap-1 rounded-full bg-surface-2 px-3 py-2.5">
            {[0, 1, 2].map((i) => (
              <motion.span key={i} className="h-1.5 w-1.5 rounded-full bg-ink-3" animate={{ opacity: [0.25, 1, 0.25], y: [0, -2, 0] }} transition={{ duration: 1, repeat: Infinity, delay: i * 0.15 }} />
            ))}
          </div>
        </div>
      )}
      <div ref={end} />
    </div>
  );
}

function Bubble({ role, text, error, children }: { role: "user" | "assistant"; text: string; error?: boolean; children?: React.ReactNode }) {
  const user = role === "user";
  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className={clsx("flex gap-2", user && "justify-end")}>
      {!user && <AriaAvatar size={28} ring={false} className="mt-0.5 shrink-0" />}
      <div
        className={clsx(
          "max-w-[85%] whitespace-pre-wrap break-words rounded-3xl px-4 py-2.5 text-sm leading-relaxed",
          user
            ? "rounded-br-lg bg-brand-600 text-white dark:bg-brand-500"
            : error
              ? "rounded-bl-lg border border-rose-300/60 bg-rose-50 text-rose-900 dark:border-rose-500/30 dark:bg-rose-500/10 dark:text-rose-100"
              : "rounded-bl-lg bg-surface-2 text-ink",
        )}
      >
        {text}
        {children}
      </div>
    </motion.div>
  );
}

export function Composer({ aria, compact = false }: { aria: Aria; compact?: boolean }) {
  const [input, setInput] = useState("");
  const listening = aria.voice.state === "listening";
  const submit = () => {
    if (!input.trim() || aria.busy) return;
    aria.send(input);
    setInput("");
  };
  return (
    <div className={clsx("border-t border-line", compact ? "p-2.5" : "p-3")}>
      {aria.voice.error && <p className="mb-2 px-2 text-xs text-rose-600 dark:text-rose-300">{aria.voice.error}</p>}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
        className="flex items-end gap-1.5 rounded-3xl border border-line bg-surface-2 p-1.5 pl-4 transition focus-within:border-brand-500"
      >
        <label htmlFor={compact ? "aria-input-mini" : "aria-input"} className="sr-only">
          Message Aria
        </label>
        <textarea
          id={compact ? "aria-input-mini" : "aria-input"}
          rows={1}
          value={input}
          maxLength={2000}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              submit();
            }
          }}
          placeholder={listening ? "Listening…" : "Message Aria…"}
          className="max-h-28 flex-1 resize-none bg-transparent py-2 text-sm text-ink outline-none placeholder:text-ink-3"
        />
        {voiceSupport.listen && !aria.callActive && (
          <button
            type="button"
            onClick={() => (listening ? aria.voice.stopListening() : aria.voice.listen())}
            aria-label={listening ? "Stop dictation" : "Speak your message"}
            className={clsx(
              "grid h-9 w-9 shrink-0 place-items-center rounded-full transition",
              listening ? "bg-teal-500 text-white" : "text-ink-2 hover:bg-surface hover:text-ink",
            )}
          >
            {listening ? <MicOff size={17} /> : <Mic size={17} />}
          </button>
        )}
        {aria.voice.state === "speaking" ? (
          <button type="button" onClick={aria.voice.stopSpeaking} aria-label="Stop speaking" className="grid h-9 w-9 shrink-0 place-items-center rounded-full bg-ink text-[var(--bg)]">
            <Square size={13} fill="currentColor" />
          </button>
        ) : (
          <button
            type="submit"
            disabled={aria.busy || !input.trim()}
            aria-label="Send"
            className="grid h-9 w-9 shrink-0 place-items-center rounded-full bg-brand-600 text-white transition hover:bg-brand-700 disabled:opacity-40 dark:bg-brand-500"
          >
            <ArrowUp size={17} />
          </button>
        )}
      </form>
    </div>
  );
}
