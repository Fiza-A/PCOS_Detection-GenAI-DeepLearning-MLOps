// Typed client for the FastAPI backend (WEBSITE/backend/server.py).

export type Feature = {
  column: string;
  label: string;
  alias: string;
  section: string;
  unit: string;
  description: string;
  derived_from: string[];
};
export type CategoryOption = { value: string; label: string };
export type Schema = {
  numerical: string[];
  categorical: string[];
  categories: Record<string, CategoryOption[]>;
  threshold: number;
  parameters: number;
};
export type Catalog = {
  sections: { id: string; title: string }[];
  features: Feature[];
  schema: Schema | null;
  schema_error?: string;
};
export type Factor = {
  column: string;
  label: string;
  value: string | number | null;
  unit: string;
  imputed: boolean;
  contribution: number;
};
export type PredictResult = {
  probability: number;
  predicted_label: 0 | 1;
  threshold: number;
  inputs_provided: number;
  inputs_imputed: string[];
  session_id: string;
  explanation: {
    baseline_probability: number;
    probability: number;
    completeness_gap: number;
    top_factors: Factor[];
  };
};
export type Metrics = Record<"accuracy" | "precision" | "recall" | "f1" | "specificity" | "roc_auc" | "pr_auc", number>;
export type ModelCard = {
  model: string;
  parameters: number;
  threshold: number;
  test_metrics: Metrics | null;
  confusion_matrix: { TN: number; FP: number; FN: number; TP: number } | null;
  best_epoch: number | null;
  epochs_run: number | null;
  genai_generators: Record<string, { status: string; numerical_fidelity: number; categorical_fidelity: number; association_fidelity: number }> | null;
  registry: { registered_models: number; production: string | null; quality_gate: string | null } | null;
  limitations: string[];
  reports_available: boolean;
};
export type Health = {
  model: { available: boolean; detail: string | null };
  assistant: { backend: string; model: string; adapter: string | null; reachable: boolean; model_present?: boolean; detail: string | null };
};
export type ToolTrace = { tool: string; arguments: Record<string, unknown>; result: Record<string, unknown> };
export type ChatResponse = { reply: string; trace: ToolTrace[]; session_id: string; has_assessment: boolean; mode: "lfm3" | "offline"; actions: string[] };

export type Doctor = {
  id: string;
  name: string;
  title: string;
  specialty: string;
  focus: string;
  experience_years: number;
  languages: string[];
  rating: number;
  reviews: number;
  modes: ("video" | "in-person")[];
  fee_inr: number;
  color: string;
  bio: string;
  next_available: string;
  availability: { date: string; slots: string[] }[];
};
export type Booking = { id: string; doctor: { id: string; name: string; specialty: string }; slot: string; end: string; mode: string; when: string; name: string };

export type Interval = { mean: number; low: number; high: number };
export type Research = {
  available: boolean;
  baselines?: { model: string; roc_auc: Interval; recall: Interval; f1: Interval; brier: Interval }[];
  bootstrap?: { metric: string; value: number; low: number; high: number }[];
  calibration?: { brier: number; ece: number; bins: { mean_predicted: number; fraction_positive: number; count: number }[] };
  ablation?: { feature_set: string; removed: string[]; roc_auc: Interval; recall: Interval }[];
  tstr?: { training_data: string; roc_auc: number; recall: number; f1: number }[];
  notes?: string[];
};

export class ApiError extends Error {
  constructor(message: string, public status: number) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...init });
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    /* non-JSON body */
  }
  if (!response.ok) {
    const detail = (body as { detail?: unknown })?.detail;
    throw new ApiError(typeof detail === "string" ? detail : `Request failed (${response.status})`, response.status);
  }
  return body as T;
}

export type Profile = {
  id: string;
  sample: boolean;
  name: string;
  preferred_name: string;
  pronouns: string;
  age: number;
  city: string;
  occupation: string;
  languages: string[];
  about: string;
  goals: string[];
  concerns: string[];
  lifestyle: Record<string, string>;
  medical: Record<string, string>;
  preferences: Record<string, string>;
  cycle_log: { start: string; length_days: number | null }[];
  assessment_date: string;
  assessment: Record<string, string>;
};

export const api = {
  health: () => request<Health>("/api/health"),
  catalog: () => request<Catalog>("/api/catalog"),
  model: () => request<ModelCard>("/api/model"),
  research: () => request<Research>("/api/research"),
  predict: (features: Record<string, string>, session_id: string | null) =>
    request<PredictResult>("/api/predict", { method: "POST", body: JSON.stringify({ features, session_id }) }),
  doctors: () => request<Doctor[]>("/api/doctors"),
  book: (body: { doctor_id: string; slot: string; name: string; contact: string; mode: string; reason: string }) =>
    request<Booking>("/api/appointments", { method: "POST", body: JSON.stringify(body) }),
  chat: (message: string, session_id: string | null) =>
    request<ChatResponse>("/api/chat", { method: "POST", body: JSON.stringify({ message, session_id }) }),
  profile: (id: string) => request<Profile>(`/api/profiles/${encodeURIComponent(id)}`),
  startProfile: (id: string, session_id: string | null) =>
    request<{ profile: Profile; result: PredictResult }>(`/api/profiles/${encodeURIComponent(id)}/start`, {
      method: "POST",
      body: JSON.stringify({ session_id }),
    }),
  clearProfile: (session_id: string | null) =>
    request<{ ok: boolean }>("/api/profiles/clear", { method: "POST", body: JSON.stringify({ session_id }) }),
};

export const SAMPLE_PROFILE_ID = "sample-diya";

export const pct = (p: number, digits = 1) => `${(p * 100).toFixed(digits)}%`;
