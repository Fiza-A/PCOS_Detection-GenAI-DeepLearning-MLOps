import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError } from "./api";
import { useStore } from "./store";
import { useVoice } from "./voice";
import type { AriaMood } from "../components/AriaAvatar";

export const ARIA_NAME = "Aria";

/** Chat + voice conversation with Aria. Call mode = hands-free: listen -> answer aloud -> listen again. */
export function useAria() {
  const { sessionId, setSessionId, messages, setMessages, refreshHealth, result, profile } = useStore();
  const [busy, setBusy] = useState(false);
  const [callActive, setCallActive] = useState(false);
  const [speakReplies, setSpeakReplies] = useState(false);
  const [mode, setMode] = useState<"lfm3" | "offline" | null>(null);
  const callRef = useRef(false);
  const speakRef = useRef(false);
  const sendRef = useRef<(t: string) => void>(() => {});
  callRef.current = callActive;
  speakRef.current = speakReplies;

  const voice = useVoice({ onFinal: (text) => sendRef.current(text) });

  const send = useCallback(
    async (raw: string) => {
      const text = raw.trim();
      if (!text) return;
      setMessages((m) => [...m, { role: "user", text }]);
      setBusy(true);
      let reply = "";
      try {
        const r = await api.chat(text, sessionId);
        setSessionId(r.session_id);
        setMode(r.mode);
        reply = r.reply;
        setMessages((m) => [...m, { role: "assistant", text: r.reply, trace: r.trace, actions: r.actions, mode: r.mode }]);
      } catch (e) {
        reply = "Sorry, I couldn't reach the server just now. Please try again in a moment.";
        setMessages((m) => [...m, { role: "assistant", text: (e as Error).message, error: true }]);
        if (e instanceof ApiError && e.status === 503) refreshHealth();
      } finally {
        setBusy(false);
      }
      if (callRef.current || speakRef.current) {
        voice.speak(reply, () => {
          if (callRef.current) window.setTimeout(() => callRef.current && voice.listen(), 250);
        });
      }
    },
    [sessionId, setSessionId, setMessages, refreshHealth, voice],
  );
  sendRef.current = send;

  const startCall = useCallback(() => {
    setCallActive(true);
    callRef.current = true;
    const hello = profile ? `Hi ${profile.preferred_name}, it's ${ARIA_NAME}. Good to hear from you again.` : `Hi, I'm ${ARIA_NAME}.`;
    const greeting = result
      ? `${hello} I've got your assessment here. What would you like to know about it?`
      : `${hello} How can I help you today?`;
    voice.speak(greeting, () => callRef.current && voice.listen());
  }, [voice, result, profile]);

  const endCall = useCallback(() => {
    setCallActive(false);
    callRef.current = false;
    voice.stopListening();
    voice.stopSpeaking();
  }, [voice]);

  // Stop talking if the component using Aria unmounts mid-call.
  useEffect(() => () => {
    callRef.current = false;
  }, []);

  const mood: AriaMood = busy ? "thinking" : voice.state === "listening" ? "listening" : voice.state === "speaking" ? "speaking" : "idle";

  return { messages, busy, send, voice, mood, callActive, startCall, endCall, speakReplies, setSpeakReplies, mode };
}
