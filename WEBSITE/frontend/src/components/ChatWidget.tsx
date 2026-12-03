import clsx from "clsx";
import { CalendarPlus, Maximize2, Phone, PhoneOff, Volume2, VolumeX, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { ARIA_NAME, useAria } from "../lib/aria";
import { useStore } from "../lib/store";
import { voiceSupport } from "../lib/voice";
import AriaAvatar from "./AriaAvatar";
import { ChatThread, Composer } from "./ChatThread";

const MOOD_LABEL = { idle: "Online", listening: "Listening…", thinking: "Thinking…", speaking: "Speaking…" } as const;

export default function ChatWidget() {
  const location = useLocation();
  const { result, openBooking, profile } = useStore();
  const [open, setOpen] = useState(false);
  const [teaser, setTeaser] = useState(false);
  const aria = useAria();

  useEffect(() => {
    let seen = false;
    try {
      seen = sessionStorage.getItem("pcos.teaser") === "1";
    } catch {
      /* ignore */
    }
    if (seen) return;
    const show = window.setTimeout(() => setTeaser(true), 2500);
    const hide = window.setTimeout(() => setTeaser(false), 11000); // don't cover the page for long
    return () => {
      window.clearTimeout(show);
      window.clearTimeout(hide);
    };
  }, []);
  const dismissTeaser = () => {
    setTeaser(false);
    try {
      sessionStorage.setItem("pcos.teaser", "1");
    } catch {
      /* ignore */
    }
  };

  if (location.pathname === "/assistant") return null;

  const greeting = profile
    ? `Hi ${profile.preferred_name} 👋 it's ${ARIA_NAME}. I remember your goals, like "${profile.goals[1]?.toLowerCase() ?? "feeling better"}". Ask me anything, or tap the phone to talk.`
    : result
    ? `Hi, I'm ${ARIA_NAME} 👋 I can see your assessment. Ask me what it means, or tap the phone to talk to me.`
    : `Hi, I'm ${ARIA_NAME} 👋 your PCOS assistant. Ask me anything, tap the phone to talk, or book a doctor.`;

  return (
    <div className="no-print fixed bottom-4 right-4 z-50 flex flex-col items-end gap-3 sm:bottom-6 sm:right-6">
      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ opacity: 0, y: 20, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 20, scale: 0.96 }}
            transition={{ type: "spring", stiffness: 260, damping: 24 }}
            className="card flex h-[min(620px,calc(100vh-120px))] w-[min(390px,calc(100vw-32px))] origin-bottom-right flex-col overflow-hidden"
            role="dialog"
            aria-label={`Chat with ${ARIA_NAME}`}
          >
            <div className="relative overflow-hidden bg-gradient-to-br from-brand-700 via-brand-600 to-fuchsia-600 px-4 pb-4 pt-4 text-white">
              <div className="flex items-center gap-3">
                <AriaAvatar size={aria.callActive ? 64 : 48} mood={aria.mood} mouth={aria.voice.mouth} />
                <div className="min-w-0 flex-1">
                  <div className="text-base font-extrabold">{ARIA_NAME}</div>
                  <div className="flex items-center gap-1.5 text-xs text-white/85">
                    <span className={clsx("h-1.5 w-1.5 rounded-full", aria.mood === "idle" ? "bg-emerald-300" : "animate-pulse bg-white")} />
                    {MOOD_LABEL[aria.mood]} · AI assistant
                  </div>
                </div>
                <Link to="/assistant" onClick={() => setOpen(false)} aria-label="Open full screen" className="grid h-8 w-8 place-items-center rounded-full text-white/85 hover:bg-white/15">
                  <Maximize2 size={15} />
                </Link>
                <button type="button" onClick={() => setOpen(false)} aria-label="Close chat" className="grid h-8 w-8 place-items-center rounded-full text-white/85 hover:bg-white/15">
                  <X size={17} />
                </button>
              </div>
              <div className="mt-3 flex flex-wrap gap-2">
                {voiceSupport.listen && (
                  <button
                    type="button"
                    onClick={aria.callActive ? aria.endCall : aria.startCall}
                    className={clsx(
                      "inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-bold transition",
                      aria.callActive ? "bg-rose-500 text-white hover:bg-rose-600" : "bg-white text-brand-700 hover:bg-white/90",
                    )}
                  >
                    {aria.callActive ? <PhoneOff size={13} /> : <Phone size={13} />} {aria.callActive ? "End call" : "Talk to Aria"}
                  </button>
                )}
                <button type="button" onClick={() => openBooking()} className="inline-flex items-center gap-1.5 rounded-full bg-white/15 px-3 py-1.5 text-xs font-bold text-white hover:bg-white/25">
                  <CalendarPlus size={13} /> Book consultation
                </button>
                {voiceSupport.speak && !aria.callActive && (
                  <button
                    type="button"
                    onClick={() => aria.setSpeakReplies((s) => !s)}
                    aria-pressed={aria.speakReplies}
                    aria-label={aria.speakReplies ? "Mute spoken replies" : "Read replies aloud"}
                    className="ml-auto grid h-7 w-7 place-items-center rounded-full bg-white/15 text-white hover:bg-white/25"
                  >
                    {aria.speakReplies ? <Volume2 size={14} /> : <VolumeX size={14} />}
                  </button>
                )}
              </div>
            </div>
            <ChatThread
              aria={aria}
              greeting={greeting}
              compact
              suggestions={result ? ["What's my result?", "Why did I get this?", "Book a doctor"] : ["What is PCOS?", "How is it diagnosed?", "Book a doctor"]}
            />
            <Composer aria={aria} compact />
            <p className="px-4 pb-2 text-center text-[10px] text-ink-3">AI assistant, not a doctor. Answers can be wrong.</p>
          </motion.div>
        )}
      </AnimatePresence>

      <AnimatePresence>
        {!open && teaser && (
          <motion.button
            type="button"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 8 }}
            onClick={() => {
              dismissTeaser();
              setOpen(true);
            }}
            className="card max-w-[240px] rounded-2xl rounded-br-md px-4 py-3 text-left text-sm text-ink"
          >
            {profile ? (
              <>
                <strong>Hi {profile.preferred_name}!</strong> Want to talk about your result or your goals?
              </>
            ) : (
              <>
                <strong>Hi, I'm {ARIA_NAME}!</strong> Want me to explain your result or help you book a doctor?
              </>
            )}
          </motion.button>
        )}
      </AnimatePresence>

      <motion.button
        type="button"
        onClick={() => {
          dismissTeaser();
          setOpen((o) => !o);
        }}
        whileHover={{ scale: 1.05 }}
        whileTap={{ scale: 0.95 }}
        aria-label={open ? `Close chat with ${ARIA_NAME}` : `Chat with ${ARIA_NAME}`}
        aria-expanded={open}
        className="relative rounded-full shadow-[0_12px_32px_-8px_rgb(124_58_237/0.6)] ring-4 ring-[var(--surface)]"
      >
        <AriaAvatar size={62} mood={aria.mood} mouth={aria.voice.mouth} ring={false} />
        <span className="absolute bottom-0.5 right-0.5 h-3.5 w-3.5 rounded-full border-2 border-[var(--surface)] bg-emerald-500" aria-hidden="true" />
      </motion.button>
    </div>
  );
}
