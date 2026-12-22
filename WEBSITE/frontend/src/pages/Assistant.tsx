import clsx from "clsx";
import { CalendarPlus, Mic, MicOff, Phone, PhoneOff, RefreshCw, Sparkles, Terminal, Volume2, VolumeX } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useRef } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { pct } from "../lib/api";
import { ARIA_NAME, useAria } from "../lib/aria";
import { useStore } from "../lib/store";
import { voiceSupport } from "../lib/voice";
import AriaAvatar from "../components/AriaAvatar";
import { ChatThread, Composer } from "../components/ChatThread";
import { Card, LinkButton, StatusPill } from "../components/ui";

const MOOD_TEXT = { idle: "Here to help", listening: "Listening…", thinking: "Thinking…", speaking: "Speaking…" } as const;

export default function Assistant() {
  const { health, refreshHealth, result, openBooking, messages, profile } = useStore();
  const aria = useAria();
  // Questions sent from other pages (e.g. the profile's "Ask Aria" shortcuts) are asked once on arrival.
  const location = useLocation();
  const navigate = useNavigate();
  const asked = useRef(false);
  useEffect(() => {
    const q = (location.state as { ask?: string } | null)?.ask;
    if (q && !asked.current) {
      asked.current = true;
      aria.send(q);
      navigate(location.pathname, { replace: true, state: null });
    }
  }, [location, navigate, aria]);
  const a = health?.assistant;
  const llmOnline = Boolean(a?.reachable && a.model_present !== false);
  const lastReply = [...messages].reverse().find((m) => m.role === "assistant" && !m.error)?.text;
  const caption = aria.voice.state === "listening" ? aria.voice.interim || "I'm listening…" : aria.voice.state === "speaking" ? lastReply : null;

  const greeting = profile && result
    ? `Hi ${profile.preferred_name}! It's ${ARIA_NAME}. I have your profile and your assessment from ${new Date(profile.assessment_date + "T00:00:00").toLocaleDateString(undefined, { day: "numeric", month: "long" })} (${pct(result.probability)}). Ask me what it means for your goals, try a what-if, or press "Start talking".`
    : result
    ? `Hi, I'm ${ARIA_NAME}! I can see your assessment (${pct(result.probability)}). Ask me what it means, try a what-if, or press "Start talking" and just speak to me.`
    : `Hi, I'm ${ARIA_NAME}, your PCOS assistant. Ask me anything, press "Start talking" to have a conversation, or book a doctor.`;

  return (
    <div className="mx-auto max-w-6xl px-4 py-8 sm:px-6 sm:py-12">
      <div className="grid gap-6 lg:grid-cols-[0.95fr_1.05fr]">
        {/* Call stage */}
        <Card className="relative flex flex-col items-center overflow-hidden px-6 pb-7 pt-8 text-center">
          <div className="mesh absolute inset-0 opacity-80" aria-hidden="true" />
          <div className="relative flex w-full items-center justify-between">
            <StatusPill tone={llmOnline ? "ok" : "warn"}>{llmOnline ? "LFM3 online" : "Quick mode"}</StatusPill>
            {aria.callActive && (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-rose-500 px-2.5 py-1 text-xs font-bold text-white">
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-white" /> Live
              </span>
            )}
          </div>
          <div className="relative mt-4">
            <AriaAvatar size={250} mood={aria.mood} mouth={aria.voice.mouth} />
          </div>
          <h1 className="relative mt-5 text-3xl font-extrabold tracking-tight text-ink">{ARIA_NAME}</h1>
          <p className="relative text-sm text-ink-2">AI health assistant · not a doctor</p>
          <motion.p key={aria.mood} initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="relative mt-2 text-sm font-semibold text-brand-700 dark:text-brand-300">
            {MOOD_TEXT[aria.mood]}
          </motion.p>

          <div className="relative mt-4 min-h-[72px] w-full">
            <AnimatePresence mode="wait">
              {caption && (
                <motion.p
                  key={aria.voice.state}
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0 }}
                  className="mx-auto line-clamp-3 max-w-md rounded-2xl bg-surface/80 px-4 py-2.5 text-sm leading-relaxed text-ink shadow-sm backdrop-blur"
                >
                  {caption}
                </motion.p>
              )}
            </AnimatePresence>
          </div>

          <div className="relative mt-2 flex items-center justify-center gap-4">
            {voiceSupport.speak && (
              <button
                type="button"
                onClick={() => aria.setSpeakReplies((s) => !s)}
                aria-pressed={aria.speakReplies || aria.callActive}
                disabled={aria.callActive}
                aria-label={aria.speakReplies ? "Mute Aria's voice" : "Let Aria speak replies"}
                className="grid h-12 w-12 place-items-center rounded-full border border-line bg-surface text-ink-2 transition hover:text-ink disabled:opacity-40"
              >
                {aria.speakReplies || aria.callActive ? <Volume2 size={20} /> : <VolumeX size={20} />}
              </button>
            )}
            {voiceSupport.listen ? (
              <motion.button
                type="button"
                whileTap={{ scale: 0.94 }}
                onClick={aria.callActive ? aria.endCall : aria.startCall}
                className={clsx(
                  "inline-flex h-16 items-center gap-2.5 rounded-full px-7 text-base font-bold text-white shadow-xl transition",
                  aria.callActive ? "bg-rose-500 shadow-rose-500/30 hover:bg-rose-600" : "bg-gradient-to-r from-brand-600 to-fuchsia-600 shadow-brand-600/30 hover:brightness-110",
                )}
              >
                {aria.callActive ? <PhoneOff size={22} /> : <Phone size={22} />}
                {aria.callActive ? "End conversation" : "Start talking"}
              </motion.button>
            ) : (
              <p className="max-w-xs text-xs text-ink-3">Live voice needs Chrome or Edge. You can still type below, and turn on the speaker to hear Aria.</p>
            )}
            {aria.callActive && (
              <button
                type="button"
                onClick={() => (aria.voice.state === "listening" ? aria.voice.stopListening() : aria.voice.listen())}
                aria-label={aria.voice.state === "listening" ? "Pause listening" : "Speak now"}
                className={clsx("grid h-12 w-12 place-items-center rounded-full border transition", aria.voice.state === "listening" ? "border-teal-500 bg-teal-500 text-white" : "border-line bg-surface text-ink-2")}
              >
                {aria.voice.state === "listening" ? <Mic size={20} /> : <MicOff size={20} />}
              </button>
            )}
          </div>
          {aria.voice.error && <p className="relative mt-3 text-xs text-rose-600 dark:text-rose-300">{aria.voice.error}</p>}

          <div className="relative mt-6 flex w-full flex-wrap justify-center gap-2 border-t border-line pt-5">
            <button type="button" onClick={() => openBooking()} className="inline-flex items-center gap-1.5 rounded-full bg-surface px-4 py-2 text-sm font-semibold text-ink shadow-sm ring-1 ring-[var(--line)] hover:ring-brand-400">
              <CalendarPlus size={16} className="text-brand-600 dark:text-brand-300" /> Book consultation
            </button>
            {!result && (
              <LinkButton to="/assess" variant="secondary" className="py-2">
                <Sparkles size={15} /> Take the assessment
              </LinkButton>
            )}
          </div>
        </Card>

        {/* Transcript */}
        <div className="flex flex-col gap-4">
          <Card className="flex h-[min(76vh,720px)] flex-col overflow-hidden">
            <div className="flex items-center gap-3 border-b border-line px-5 py-3.5">
              <div className="min-w-0">
                <div className="font-bold text-ink">Conversation</div>
                <div className="truncate font-mono text-[11px] text-ink-3">
                  {aria.mode === "offline" || !llmOnline ? "quick mode · same model tools, no LLM" : `${a?.backend} · ${a?.model}${a?.adapter ? " + LoRA" : ""}`}
                </div>
              </div>
            </div>
            <ChatThread
              aria={aria}
              greeting={greeting}
              suggestions={
                result
                  ? ["What's my result?", "Why did I get this result?", "What if my BMI was 23?", "Would regular exercise help?", "I want to see a doctor"]
                  : ["What is PCOS?", "How is PCOS diagnosed?", "What is AMH?", "How accurate is this model?", "Book an endocrinologist"]
              }
            />
            <Composer aria={aria} />
          </Card>
          {!llmOnline && (
            <Card className="p-4">
              <div className="flex items-start gap-3">
                <Terminal size={18} className="mt-0.5 shrink-0 text-ink-3" />
                <div className="text-xs leading-relaxed text-ink-2">
                  <strong className="text-ink">Aria is in quick mode.</strong> She still uses the real model tools, but answers from templates. For full LFM3 conversation, install{" "}
                  <a href="https://ollama.com" target="_blank" rel="noreferrer" className="font-semibold text-brand-600 underline dark:text-brand-300">Ollama</a> and run{" "}
                  <code className="rounded bg-surface-2 px-1.5 py-0.5 font-mono">ollama pull {a?.model ?? "hf.co/LiquidAI/LFM3-1.7B-GGUF:Q4_K_M"}</code>
                  <button type="button" onClick={refreshHealth} className="ml-2 inline-flex items-center gap-1 font-semibold text-brand-600 dark:text-brand-300">
                    <RefreshCw size={12} /> check again
                  </button>
                </div>
              </div>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
