import clsx from "clsx";
import { Activity, CalendarPlus, Heart, LogOut, MessageCircle, Moon, Salad, Sparkles, Target, UserRound } from "lucide-react";
import { motion } from "motion/react";
import { useEffect, useState, type ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import { api, pct, SAMPLE_PROFILE_ID, type Profile as ProfileT } from "../lib/api";
import { ARIA_NAME } from "../lib/aria";
import { useStore } from "../lib/store";
import { Button, Card, Eyebrow, Notice, Skeleton, StatusPill } from "../components/ui";

const initials = (name: string) => name.split(" ").map((w) => w[0]).slice(0, 2).join("");
const nice = (key: string) => key.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
const fmtDate = (iso: string) => new Date(iso + "T00:00:00").toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });

function Avatar({ name, size = "lg" }: { name: string; size?: "lg" | "sm" }) {
  return (
    <span
      className={clsx(
        "grid shrink-0 place-items-center rounded-full bg-gradient-to-br from-rose-400 via-fuchsia-500 to-brand-600 font-extrabold text-white shadow-lg shadow-fuchsia-500/25",
        size === "lg" ? "h-20 w-20 text-2xl" : "h-9 w-9 text-sm",
      )}
      aria-hidden="true"
    >
      {initials(name)}
    </span>
  );
}

function Section({ icon, title, children, className }: { icon: ReactNode; title: string; children: ReactNode; className?: string }) {
  return (
    <Card className={clsx("p-5 sm:p-6", className)}>
      <h2 className="flex items-center gap-2 text-base font-bold text-ink">
        <span className="grid h-8 w-8 place-items-center rounded-lg bg-brand-100 text-brand-700 dark:bg-brand-500/20 dark:text-brand-200">{icon}</span>
        {title}
      </h2>
      <div className="mt-4">{children}</div>
    </Card>
  );
}

/** Logged cycle lengths against the typical 21-35 day range. */
function CycleChart({ log }: { log: ProfileT["cycle_log"] }) {
  const done = log.filter((c) => c.length_days);
  const max = Math.max(60, ...done.map((c) => c.length_days ?? 0));
  const current = log.find((c) => !c.length_days);
  return (
    <div>
      <div className="relative h-40">
        <div
          className="absolute inset-x-0 rounded-md bg-emerald-500/10 ring-1 ring-inset ring-emerald-500/30"
          style={{ bottom: `${(21 / max) * 100}%`, height: `${((35 - 21) / max) * 100}%` }}
        >
          <span className="absolute left-1.5 top-0.5 text-[10px] font-semibold text-emerald-700 dark:text-emerald-300">typical 21–35 days</span>
        </div>
        <div className="relative flex h-full items-end gap-3 pl-24 pr-1 sm:pl-28">
          {done.map((c, i) => (
            <div key={c.start} className="flex h-full flex-1 flex-col items-center justify-end">
              <span className="mb-1 text-xs font-bold text-ink">{c.length_days}d</span>
              <motion.div
                initial={{ height: 0 }}
                animate={{ height: `${((c.length_days ?? 0) / max) * 100}%` }}
                transition={{ delay: i * 0.08, type: "spring", bounce: 0.2 }}
                className="w-full max-w-12 rounded-t-lg bg-gradient-to-t from-fuchsia-500 to-brand-500"
              />
            </div>
          ))}
        </div>
      </div>
      <div className="mt-2 flex gap-3 pl-24 pr-1 sm:pl-28">
        {done.map((c) => (
          <span key={c.start} className="flex-1 text-center text-[11px] text-ink-3">
            {new Date(c.start + "T00:00:00").toLocaleDateString(undefined, { month: "short" })}
          </span>
        ))}
      </div>
      {current && <p className="mt-3 text-sm text-ink-2">Current cycle started {fmtDate(current.start)}.</p>}
    </div>
  );
}

function KeyValues({ data }: { data: Record<string, string> }) {
  return (
    <dl className="grid gap-3">
      {Object.entries(data).map(([k, v]) => (
        <div key={k} className="grid gap-0.5 sm:grid-cols-[8.5rem_1fr] sm:gap-3">
          <dt className="text-xs font-bold uppercase tracking-wide text-ink-3 sm:pt-0.5">{nice(k)}</dt>
          <dd className="text-sm text-ink">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Shown before signing in: a preview of the sample user and what personalisation does. */
function SamplePreview() {
  const { signInSample, profileBusy } = useStore();
  const navigate = useNavigate();
  const [sample, setSample] = useState<ProfileT | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.profile(SAMPLE_PROFILE_ID).then(setSample).catch((e: Error) => setError(e.message));
  }, []);

  const start = async () => {
    setError(null);
    try {
      await signInSample(SAMPLE_PROFILE_ID);
      window.scrollTo({ top: 0 });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not load the profile.");
    }
  };

  return (
    <div className="mx-auto max-w-3xl px-4 py-10 sm:px-6 sm:py-14">
      <Eyebrow>Personalised Aria</Eyebrow>
      <h1 className="mt-2 text-3xl font-extrabold tracking-tight text-ink sm:text-4xl">Try Aria with a sample user</h1>
      <p className="mt-3 text-lg leading-relaxed text-ink-2">
        Load a fictional user with her own story, goals, cycle log and saved assessment. {ARIA_NAME} then greets her by name, connects answers to
        her goals and matches how she likes to be spoken to.
      </p>
      {error && <Notice tone="error" className="mt-6">{error}</Notice>}
      <Card className="mt-8 overflow-hidden">
        {sample ? (
          <div className="p-6 sm:p-8">
            <div className="flex flex-wrap items-center gap-4">
              <Avatar name={sample.name} />
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="text-2xl font-extrabold text-ink">{sample.name}</h2>
                  <StatusPill tone="neutral">Sample · fictional</StatusPill>
                </div>
                <p className="text-ink-2">
                  {sample.age} · {sample.occupation} · {sample.city}
                </p>
              </div>
            </div>
            <p className="mt-5 leading-relaxed text-ink-2">{sample.about}</p>
            <div className="mt-5 flex flex-wrap gap-2">
              {sample.goals.map((g) => (
                <span key={g} className="rounded-full bg-brand-50 px-3 py-1 text-xs font-semibold text-brand-700 dark:bg-brand-500/15 dark:text-brand-200">
                  {g}
                </span>
              ))}
            </div>
            <div className="mt-7 flex flex-wrap gap-3">
              <Button onClick={start} disabled={profileBusy}>
                <UserRound size={16} /> {profileBusy ? "Loading…" : `Continue as ${sample.preferred_name}`}
              </Button>
              <Button variant="secondary" onClick={() => navigate("/assess")}>
                Use my own answers instead
              </Button>
            </div>
          </div>
        ) : (
          !error && (
            <div className="space-y-3 p-8">
              <Skeleton className="h-20 w-20 rounded-full" />
              <Skeleton className="h-6 w-1/2" />
              <Skeleton className="h-16" />
            </div>
          )
        )}
      </Card>
      <p className="mt-4 text-xs text-ink-3">The sample user is invented for this demo. Profile data stays in this browser tab and in server memory for the session.</p>
    </div>
  );
}

export default function Profile() {
  const { profile, result, signOut, openBooking } = useStore();
  const navigate = useNavigate();
  if (!profile) return <SamplePreview />;

  const ask = (q: string) => navigate("/assistant", { state: { ask: q } });
  const suggestions = [
    `What does my result mean for my goal to ${profile.goals[1]?.replace(/^\w/, (c) => c.toLowerCase()) ?? "feel better"}?`,
    "Why is my result what it is?",
    "What if I exercised regularly?",
    `Can you find me a gynaecologist?`,
  ];

  return (
    <div className="mx-auto max-w-6xl px-4 py-8 sm:px-6 sm:py-12">
      {/* Header */}
      <Card className="relative overflow-hidden p-6 sm:p-8">
        <div className="pointer-events-none absolute -right-16 -top-24 h-64 w-64 rounded-full bg-fuchsia-400/20 blur-3xl" />
        <div className="relative flex flex-col gap-6 md:flex-row md:items-center md:justify-between">
          <div className="flex min-w-0 items-center gap-4">
            <Avatar name={profile.name} />
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="text-2xl font-extrabold tracking-tight text-ink sm:text-3xl">Hi, {profile.preferred_name}</h1>
                {profile.sample && <StatusPill tone="neutral">Sample profile</StatusPill>}
              </div>
              <p className="mt-1 text-ink-2">
                {profile.name} · {profile.age} · {profile.occupation} · {profile.city}
              </p>
              <p className="text-sm text-ink-3">
                {profile.pronouns} · speaks {profile.languages.join(", ")}
              </p>
            </div>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button onClick={() => navigate("/assistant")}>
              <MessageCircle size={16} /> Talk to {ARIA_NAME}
            </Button>
            <Button variant="secondary" onClick={() => openBooking()}>
              <CalendarPlus size={16} /> Book
            </Button>
            <Button variant="ghost" onClick={() => signOut().then(() => navigate("/profile"))}>
              <LogOut size={16} /> Sign out
            </Button>
          </div>
        </div>
      </Card>

      <div className="mt-6 grid gap-6 lg:grid-cols-3">
        {/* Latest assessment + ask Aria */}
        <Card className="p-5 sm:p-6 lg:col-span-1">
          <Eyebrow>Latest assessment</Eyebrow>
          <p className="mt-1 text-sm text-ink-3">{fmtDate(profile.assessment_date)}</p>
          {result ? (
            <>
              <div className="mt-3 text-5xl font-extrabold tracking-tight text-gradient">{pct(result.probability, 0)}</div>
              <p className="mt-1 text-sm text-ink-2">
                screening estimate · {result.inputs_provided} of 41 answers given
              </p>
              <Button variant="secondary" className="mt-4 w-full" onClick={() => navigate("/result")}>
                See full result
              </Button>
            </>
          ) : (
            <p className="mt-3 text-sm text-ink-2">No result loaded.</p>
          )}
          <div className="mt-6 border-t border-line pt-5">
            <p className="flex items-center gap-1.5 text-sm font-bold text-ink">
              <Sparkles size={15} className="text-brand-600 dark:text-brand-300" /> Ask {ARIA_NAME}
            </p>
            <div className="mt-3 flex flex-col gap-2">
              {suggestions.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => ask(q)}
                  className="rounded-xl border border-line bg-surface px-3 py-2 text-left text-sm text-ink-2 transition hover:border-brand-400 hover:text-ink"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        </Card>

        <div className="grid gap-6 lg:col-span-2">
          <Section icon={<Heart size={16} />} title="About">
            <p className="leading-relaxed text-ink-2">{profile.about}</p>
          </Section>

          <div className="grid gap-6 md:grid-cols-2">
            <Section icon={<Target size={16} />} title="Goals">
              <ul className="space-y-2">
                {profile.goals.map((g) => (
                  <li key={g} className="flex gap-2 text-sm text-ink">
                    <span className="mt-1.5 h-2 w-2 shrink-0 rounded-full bg-brand-500" />
                    {g}
                  </li>
                ))}
              </ul>
            </Section>
            <Section icon={<Activity size={16} />} title="Concerns">
              <ul className="space-y-2">
                {profile.concerns.map((c) => (
                  <li key={c} className="flex gap-2 text-sm text-ink">
                    <span className="mt-1.5 h-2 w-2 shrink-0 rounded-full bg-rose-400" />
                    {c}
                  </li>
                ))}
              </ul>
            </Section>
          </div>

          <Section icon={<Moon size={16} />} title="Cycle log">
            <CycleChart log={profile.cycle_log} />
          </Section>

          <div className="grid gap-6 md:grid-cols-2">
            <Section icon={<Salad size={16} />} title="Lifestyle">
              <KeyValues data={profile.lifestyle} />
            </Section>
            <Section icon={<UserRound size={16} />} title="Health background">
              <KeyValues data={profile.medical} />
            </Section>
          </div>

          <Section icon={<Sparkles size={16} />} title={`How ${ARIA_NAME} talks to ${profile.preferred_name}`}>
            <KeyValues data={profile.preferences} />
            <p className="mt-4 text-xs text-ink-3">
              {ARIA_NAME} uses this profile to personalise the conversation only. Every number still comes from the model's tools, and nothing here is a
              diagnosis.
            </p>
          </Section>
        </div>
      </div>
    </div>
  );
}
