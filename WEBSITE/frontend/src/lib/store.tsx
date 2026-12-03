import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { api, type Catalog, type Health, type PredictResult, type Profile } from "./api";

// Per-tab state. sessionStorage only: answers are health data, so they are not kept after the tab closes.
const read = <T,>(key: string, fallback: T): T => {
  try {
    const raw = sessionStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
};
const write = (key: string, value: unknown) => {
  try {
    sessionStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* storage unavailable */
  }
};

export type ChatMessage = { role: "user" | "assistant"; text: string; trace?: import("./api").ToolTrace[]; error?: boolean; actions?: string[]; mode?: string };

type Store = {
  catalog: Catalog | null;
  catalogError: string | null;
  health: Health | null;
  refreshHealth: () => void;
  values: Record<string, string>;
  setValue: (column: string, value: string) => void;
  clearValues: () => void;
  result: PredictResult | null;
  setResult: (r: PredictResult) => void;
  sessionId: string | null;
  setSessionId: (id: string) => void;
  messages: ChatMessage[];
  setMessages: (fn: (m: ChatMessage[]) => ChatMessage[]) => void;
  booking: { open: boolean; doctorId: string | null };
  openBooking: (doctorId?: string | null) => void;
  closeBooking: () => void;
  profile: Profile | null;
  profileBusy: boolean;
  signInSample: (id: string) => Promise<void>;
  signOut: () => Promise<void>;
};

const Ctx = createContext<Store | null>(null);

const DERIVED: Record<string, [string, string, (a: number, b: number) => number]> = {
  BMI: ["Weight (Kg)", "Height(Cm) ", (w, h) => w / (h / 100) ** 2],
  "Waist:Hip Ratio": ["Waist(inch)", "Hip(inch)", (w, h) => w / h],
  "FSH/LH": ["FSH(mIU/mL)", "LH(mIU/mL)", (f, l) => f / l],
};

export function StoreProvider({ children }: { children: ReactNode }) {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [values, setValues] = useState<Record<string, string>>(() => read("pcos.values", {}));
  const [manual, setManual] = useState<string[]>(() => read("pcos.manual", []));
  const [result, setResultState] = useState<PredictResult | null>(() => read("pcos.result", null));
  const [sessionId, setSessionIdState] = useState<string | null>(() => read("pcos.session", null));
  const [messages, setMessagesState] = useState<ChatMessage[]>(() => read("pcos.chat", []));
  const [booking, setBooking] = useState<{ open: boolean; doctorId: string | null }>({ open: false, doctorId: null });
  const [profile, setProfileState] = useState<Profile | null>(() => read("pcos.profile", null));
  const [profileBusy, setProfileBusy] = useState(false);

  const refreshHealth = useCallback(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
  }, []);

  useEffect(() => {
    api.catalog().then(setCatalog).catch((e: Error) => setCatalogError(e.message));
    refreshHealth();
  }, [refreshHealth]);

  useEffect(() => write("pcos.values", values), [values]);
  useEffect(() => write("pcos.manual", manual), [manual]);
  useEffect(() => write("pcos.chat", messages), [messages]);
  useEffect(() => write("pcos.profile", profile), [profile]);

  // "Sign in" as a sample user: the server scores their saved assessment and personalises the chat session.
  const signInSample = useCallback(async (id: string) => {
    setProfileBusy(true);
    try {
      const { profile: p, result: r } = await api.startProfile(id, sessionId);
      setValues(p.assessment);
      setManual([]);
      setResultState(r);
      write("pcos.result", r);
      setSessionIdState(r.session_id);
      write("pcos.session", r.session_id);
      setMessagesState([]);
      setProfileState(p);
    } finally {
      setProfileBusy(false);
    }
  }, [sessionId]);

  const signOut = useCallback(async () => {
    try {
      await api.clearProfile(sessionId);
    } catch {
      /* server may have restarted; clearing locally is enough */
    }
    setProfileState(null);
    setValues({});
    setManual([]);
    setResultState(null);
    write("pcos.result", null);
    setMessagesState([]);
  }, [sessionId]);

  const setValue = useCallback((column: string, value: string) => {
    setManual((m) => {
      if (!(column in DERIVED)) return m;
      return value === "" ? m.filter((c) => c !== column) : m.includes(column) ? m : [...m, column];
    });
    setValues((prev) => {
      const next = { ...prev, [column]: value };
      for (const [target, [a, b, fn]] of Object.entries(DERIVED)) {
        if (target === column || manual.includes(target)) continue;
        if (column !== a && column !== b) continue;
        const x = parseFloat(next[a] ?? ""), y = parseFloat(next[b] ?? "");
        const v = fn(x, y);
        next[target] = Number.isFinite(v) && y !== 0 ? String(Math.round(v * 100) / 100) : "";
      }
      return next;
    });
  }, [manual]);

  const value = useMemo<Store>(() => ({
    catalog, catalogError, health, refreshHealth, values, setValue,
    clearValues: () => { setValues({}); setManual([]); },
    result,
    setResult: (r) => { setResultState(r); write("pcos.result", r); setMessagesState([]); },
    sessionId,
    setSessionId: (id) => { setSessionIdState(id); write("pcos.session", id); },
    messages,
    setMessages: (fn) => setMessagesState(fn),
    booking,
    openBooking: (doctorId = null) => setBooking({ open: true, doctorId }),
    closeBooking: () => setBooking((b) => ({ ...b, open: false })),
    profile, profileBusy, signInSample, signOut,
  }), [catalog, catalogError, health, refreshHealth, values, setValue, result, sessionId, messages, booking, profile, profileBusy, signInSample, signOut]);

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useStore() {
  const ctx = useContext(Ctx);
  if (!ctx) throw new Error("useStore must be used inside StoreProvider");
  return ctx;
}

export const isFilled = (v: string | undefined) => v !== undefined && v.trim() !== "";
