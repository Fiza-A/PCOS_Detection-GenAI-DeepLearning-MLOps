// Free, on-device voice using the browser's Web Speech API (no keys, no servers).
// Speech-to-text: Chrome / Edge / Safari. Text-to-speech: all modern browsers.
import { useCallback, useEffect, useRef, useState } from "react";

type Recognition = {
  lang: string;
  interimResults: boolean;
  continuous: boolean;
  maxAlternatives: number;
  start: () => void;
  stop: () => void;
  abort: () => void;
  onresult: ((e: { resultIndex: number; results: ArrayLike<ArrayLike<{ transcript: string }> & { isFinal: boolean }> }) => void) | null;
  onend: (() => void) | null;
  onerror: ((e: { error: string }) => void) | null;
};
type RecognitionCtor = new () => Recognition;

const RecognitionImpl: RecognitionCtor | undefined =
  typeof window !== "undefined" ? ((window as unknown as Record<string, RecognitionCtor>).SpeechRecognition ?? (window as unknown as Record<string, RecognitionCtor>).webkitSpeechRecognition) : undefined;

export const voiceSupport = {
  listen: Boolean(RecognitionImpl),
  speak: typeof window !== "undefined" && "speechSynthesis" in window,
};

/** Pick a natural-sounding female English voice when the OS offers one (Indian English first). */
function pickVoice(): SpeechSynthesisVoice | null {
  if (!voiceSupport.speak) return null;
  const voices = window.speechSynthesis.getVoices();
  const prefs = [/neerja/i, /heera/i, /en-IN.*female/i, /aria/i, /jenny/i, /samantha/i, /google uk english female/i, /zira/i, /female/i, /google us english/i];
  for (const re of prefs) {
    const hit = voices.find((v) => re.test(`${v.name} ${v.lang}`) && v.lang.toLowerCase().startsWith("en"));
    if (hit) return hit;
  }
  return voices.find((v) => v.lang.toLowerCase().startsWith("en")) ?? null;
}

/** Make text sound natural when read aloud. */
export function speakable(text: string): string {
  return text
    .replace(/^\s*-\s+/gm, "")
    .replace(/\n+/g, ". ")
    .replace(/\bPCOS\b/g, "P C O S")
    .replace(/\bAMH\b/g, "A M H")
    .replace(/\bBMI\b/g, "B M I")
    .replace(/\bROC-AUC\b/gi, "R O C A U C")
    .replace(/(\d+(?:\.\d+)?)\s*%/g, "$1 percent")
    .replace(/\+(\d)/g, "plus $1")
    .replace(/[-–]\s*(\d+(?:\.\d+)?) points/g, "minus $1 points")
    .replace(/["“”]/g, "")
    .replace(/\.\s*\./g, ".");
}

export type VoiceState = "idle" | "listening" | "speaking";

export function useVoice({ onFinal }: { onFinal: (text: string) => void }) {
  const [state, setState] = useState<VoiceState>("idle");
  const [interim, setInterim] = useState("");
  const [error, setError] = useState<string | null>(null);
  const mouth = useRef(0); // 0..1, read every frame by the avatar
  const boost = useRef(0);
  const recog = useRef<Recognition | null>(null);
  const finalText = useRef("");
  const onFinalRef = useRef(onFinal);
  onFinalRef.current = onFinal;

  // Drive mouth openness while speaking: syllable-rate oscillation + a kick on each word boundary.
  useEffect(() => {
    let frame = 0;
    const tick = (t: number) => {
      if (state === "speaking") {
        boost.current *= 0.9;
        const syllable = Math.abs(Math.sin(t / 85)) * 0.55 + Math.abs(Math.sin(t / 47)) * 0.25;
        const target = Math.min(1, 0.15 + syllable * 0.7 + boost.current * 0.5);
        mouth.current += (target - mouth.current) * 0.35;
      } else {
        mouth.current += (0 - mouth.current) * 0.25;
      }
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [state]);

  useEffect(() => {
    if (voiceSupport.speak) window.speechSynthesis.getVoices(); // warm up the voice list
    return () => {
      recog.current?.abort();
      if (voiceSupport.speak) window.speechSynthesis.cancel();
    };
  }, []);

  const listen = useCallback(() => {
    if (!RecognitionImpl) {
      setError("Voice input isn't supported in this browser. Try Chrome or Edge, or type instead.");
      return;
    }
    if (voiceSupport.speak) window.speechSynthesis.cancel();
    recog.current?.abort();
    const r = new RecognitionImpl();
    r.lang = navigator.language?.startsWith("en") ? navigator.language : "en-IN";
    r.interimResults = true;
    r.continuous = false;
    r.maxAlternatives = 1;
    finalText.current = "";
    setInterim("");
    setError(null);
    r.onresult = (e) => {
      let live = "";
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const res = e.results[i];
        if (res.isFinal) finalText.current += res[0].transcript;
        else live += res[0].transcript;
      }
      setInterim((finalText.current + " " + live).trim());
    };
    r.onerror = (e) => {
      if (e.error === "not-allowed" || e.error === "service-not-allowed") setError("Microphone permission was blocked. Allow it in the address bar to talk to Aria.");
      else if (e.error !== "no-speech" && e.error !== "aborted") setError(`Voice input error: ${e.error}`);
    };
    r.onend = () => {
      setState((s) => (s === "listening" ? "idle" : s));
      const text = finalText.current.trim();
      setInterim("");
      if (text) onFinalRef.current(text);
    };
    recog.current = r;
    setState("listening");
    try {
      r.start();
    } catch {
      setState("idle");
    }
  }, []);

  const stopListening = useCallback(() => recog.current?.stop(), []);

  const speak = useCallback((text: string, onEnd?: () => void) => {
    if (!voiceSupport.speak) {
      onEnd?.();
      return;
    }
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(speakable(text));
    const v = pickVoice();
    if (v) u.voice = v;
    u.rate = 1.0;
    u.pitch = 1.08;
    u.onstart = () => setState("speaking");
    u.onboundary = () => {
      boost.current = 1;
    };
    const done = () => {
      setState("idle");
      onEnd?.();
    };
    u.onend = done;
    u.onerror = done;
    window.speechSynthesis.speak(u);
  }, []);

  const stopSpeaking = useCallback(() => {
    if (voiceSupport.speak) window.speechSynthesis.cancel();
    setState("idle");
  }, []);

  return { state, interim, error, mouth, listen, stopListening, speak, stopSpeaking };
}
