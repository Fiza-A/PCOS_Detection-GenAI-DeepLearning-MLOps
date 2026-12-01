import clsx from "clsx";
import { ArrowLeft, BadgeCheck, CalendarCheck2, CalendarPlus, Clock, Languages, Loader2, MapPin, Star, Video, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { api, pct, type Booking, type Doctor } from "../lib/api";
import { useStore } from "../lib/store";
import { Button, Notice } from "./ui";

// Literal class names so Tailwind generates the gradients the API refers to.
export const DOCTOR_GRADIENTS = [
  "from-violet-500 to-fuchsia-500", "from-sky-500 to-indigo-500", "from-rose-500 to-pink-500",
  "from-amber-500 to-orange-500", "from-emerald-500 to-teal-500", "from-cyan-500 to-blue-500",
];

export function DoctorAvatar({ doctor, size = 56 }: { doctor: Pick<Doctor, "name" | "color">; size?: number }) {
  const initials = doctor.name.replace(/^Dr\.\s*/, "").split(" ").map((p) => p[0]).slice(0, 2).join("");
  return (
    <span
      className={clsx("grid shrink-0 place-items-center rounded-2xl bg-gradient-to-br font-extrabold text-white shadow-md", DOCTOR_GRADIENTS.includes(doctor.color) ? doctor.color : DOCTOR_GRADIENTS[0])}
      style={{ width: size, height: size, fontSize: size * 0.34 }}
      aria-hidden="true"
    >
      {initials}
    </span>
  );
}

export function Stars({ rating, reviews }: { rating: number; reviews: number }) {
  return (
    <span className="inline-flex items-center gap-1 text-xs text-ink-2">
      <Star size={13} className="fill-amber-400 text-amber-400" />
      <strong className="text-ink">{rating.toFixed(1)}</strong> ({reviews})
    </span>
  );
}

const time12 = (iso: string) => new Date(iso).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
const dayLabel = (iso: string) => {
  const d = new Date(`${iso}T00:00`);
  return { wd: d.toLocaleDateString([], { weekday: "short" }), day: d.getDate(), mon: d.toLocaleDateString([], { month: "short" }) };
};

function downloadIcs(b: Booking) {
  const fmt = (iso: string) => iso.replace(/[-:]/g, "").slice(0, 13) + "00";
  const ics = [
    "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//OvaSense//Demo booking//EN", "BEGIN:VEVENT",
    `UID:${b.id}@ovasense.local`, `DTSTAMP:${fmt(new Date().toISOString().slice(0, 16))}`,
    `DTSTART:${fmt(b.slot)}`, `DTEND:${fmt(b.end)}`,
    `SUMMARY:${b.mode === "video" ? "Video" : "In-person"} consultation with ${b.doctor.name}`,
    `DESCRIPTION:${b.doctor.specialty}. Booking ${b.id} (OvaSense demo).`, "END:VEVENT", "END:VCALENDAR",
  ].join("\r\n");
  const url = URL.createObjectURL(new Blob([ics], { type: "text/calendar" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: `consultation-${b.id}.ics` });
  a.click();
  URL.revokeObjectURL(url);
}

export default function BookingModal() {
  const { booking, closeBooking, result } = useStore();
  const [doctors, setDoctors] = useState<Doctor[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [doctorId, setDoctorId] = useState<string | null>(null);
  const [day, setDay] = useState<string | null>(null);
  const [slot, setSlot] = useState<string | null>(null);
  const [mode, setMode] = useState<"video" | "in-person">("video");
  const [form, setForm] = useState({ name: "", contact: "", reason: "" });
  const [shareResult, setShareResult] = useState(true);
  const [saving, setSaving] = useState(false);
  const [done, setDone] = useState<Booking | null>(null);

  useEffect(() => {
    if (!booking.open) return;
    setDone(null);
    setError(null);
    setSlot(null);
    setDoctorId(booking.doctorId);
    api.doctors().then(setDoctors).catch((e: Error) => setError(e.message));
  }, [booking.open, booking.doctorId]);

  useEffect(() => {
    if (!booking.open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && closeBooking();
    window.addEventListener("keydown", onKey);
    document.body.style.overflow = "hidden";
    return () => {
      window.removeEventListener("keydown", onKey);
      document.body.style.overflow = "";
    };
  }, [booking.open, closeBooking]);

  const doctor = useMemo(() => doctors?.find((d) => d.id === doctorId) ?? null, [doctors, doctorId]);
  useEffect(() => {
    if (doctor) {
      setDay(doctor.availability[0]?.date ?? null);
      setMode(doctor.modes[0]);
      setSlot(null);
    }
  }, [doctor]);

  const step = done ? 3 : !doctor ? 0 : !slot ? 1 : 2;
  const slots = doctor?.availability.find((d) => d.date === day)?.slots ?? [];

  const confirm = async () => {
    if (!doctor || !slot) return;
    setSaving(true);
    setError(null);
    const reason = [form.reason.trim(), shareResult && result ? `Shared from OvaSense screening: model probability ${pct(result.probability)}.` : ""].filter(Boolean).join(" ");
    try {
      setDone(await api.book({ doctor_id: doctor.id, slot, name: form.name, contact: form.contact, mode, reason }));
    } catch (e) {
      setError((e as Error).message);
      api.doctors().then(setDoctors).catch(() => {});
    } finally {
      setSaving(false);
    }
  };

  return (
    <AnimatePresence>
      {booking.open && (
        <motion.div className="fixed inset-0 z-[60] flex items-end justify-center bg-black/40 p-0 backdrop-blur-sm sm:items-center sm:p-6" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={closeBooking}>
          <motion.div
            role="dialog"
            aria-modal="true"
            aria-label="Book a consultation"
            onClick={(e) => e.stopPropagation()}
            initial={{ y: 40, opacity: 0 }}
            animate={{ y: 0, opacity: 1 }}
            exit={{ y: 40, opacity: 0 }}
            transition={{ type: "spring", stiffness: 280, damping: 28 }}
            className="card flex max-h-[92vh] w-full max-w-2xl flex-col overflow-hidden rounded-b-none sm:rounded-b-[1.5rem]"
          >
            <div className="flex items-center gap-3 border-b border-line px-5 py-4">
              {step > 0 && step < 3 && (
                <button type="button" onClick={() => (step === 2 ? setSlot(null) : setDoctorId(null))} aria-label="Back" className="grid h-9 w-9 place-items-center rounded-full text-ink-2 hover:bg-surface-2">
                  <ArrowLeft size={18} />
                </button>
              )}
              <div className="min-w-0 flex-1">
                <div className="text-lg font-extrabold text-ink">{["Choose a clinician", "Pick a time", "Your details", "You're booked!"][step]}</div>
                <div className="text-xs text-ink-3">Step {Math.min(step + 1, 3)} of 3 · Demo booking with fictional clinicians</div>
              </div>
              <button type="button" onClick={closeBooking} aria-label="Close" className="grid h-9 w-9 place-items-center rounded-full text-ink-2 hover:bg-surface-2">
                <X size={18} />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-5">
              {error && <Notice tone="error" className="mb-4">{error}</Notice>}
              {!doctors && !error && (
                <div className="grid place-items-center py-16 text-ink-3">
                  <Loader2 className="animate-spin" />
                </div>
              )}

              {step === 0 && doctors && (
                <div className="grid gap-3">
                  {doctors.map((d) => (
                    <button key={d.id} type="button" onClick={() => setDoctorId(d.id)} className="flex items-center gap-4 rounded-2xl border border-line p-4 text-left transition hover:border-brand-400 hover:bg-surface-2">
                      <DoctorAvatar doctor={d} size={52} />
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-x-2">
                          <span className="font-bold text-ink">{d.name}</span>
                          <Stars rating={d.rating} reviews={d.reviews} />
                        </div>
                        <div className="text-sm text-brand-700 dark:text-brand-300">{d.specialty} · {d.experience_years} yrs experience</div>
                        <div className="mt-0.5 truncate text-xs text-ink-3">Next: {d.next_available} · ₹{d.fee_inr}</div>
                      </div>
                    </button>
                  ))}
                </div>
              )}

              {step >= 1 && step < 3 && doctor && (
                <div className="mb-5 flex items-center gap-3 rounded-2xl bg-surface-2 p-3">
                  <DoctorAvatar doctor={doctor} size={44} />
                  <div className="min-w-0">
                    <div className="font-bold text-ink">{doctor.name}</div>
                    <div className="truncate text-xs text-ink-2">{doctor.specialty} · {doctor.title}</div>
                  </div>
                  {slot && (
                    <div className="ml-auto text-right text-xs">
                      <div className="font-bold text-ink">{new Date(slot).toLocaleDateString([], { weekday: "short", day: "numeric", month: "short" })}</div>
                      <div className="text-ink-2">{time12(slot)} · {mode}</div>
                    </div>
                  )}
                </div>
              )}

              {step === 1 && doctor && (
                <>
                  {doctor.modes.length > 1 && (
                    <div className="mb-4 inline-flex rounded-full border border-line p-1">
                      {doctor.modes.map((m) => (
                        <button key={m} type="button" onClick={() => setMode(m)} className={clsx("inline-flex items-center gap-1.5 rounded-full px-4 py-1.5 text-sm font-semibold", mode === m ? "bg-brand-600 text-white dark:bg-brand-500" : "text-ink-2")}>
                          {m === "video" ? <Video size={14} /> : <MapPin size={14} />} {m === "video" ? "Video call" : "In person"}
                        </button>
                      ))}
                    </div>
                  )}
                  <div className="-mx-1 flex gap-2 overflow-x-auto px-1 pb-2">
                    {doctor.availability.map((d) => {
                      const l = dayLabel(d.date);
                      return (
                        <button
                          key={d.date}
                          type="button"
                          onClick={() => setDay(d.date)}
                          className={clsx("flex w-16 shrink-0 flex-col items-center rounded-2xl border py-2.5 transition", day === d.date ? "border-brand-600 bg-brand-600 text-white dark:border-brand-500 dark:bg-brand-500" : "border-line text-ink hover:border-brand-400")}
                        >
                          <span className="text-[11px] font-semibold uppercase opacity-80">{l.wd}</span>
                          <span className="text-xl font-extrabold leading-tight">{l.day}</span>
                          <span className="text-[11px] opacity-80">{l.mon}</span>
                        </button>
                      );
                    })}
                  </div>
                  <div className="mt-4 grid grid-cols-3 gap-2 sm:grid-cols-4">
                    {slots.map((s) => (
                      <button key={s} type="button" onClick={() => setSlot(s)} className="rounded-xl border border-line py-2.5 text-sm font-semibold text-ink transition hover:border-brand-500 hover:bg-brand-50 dark:hover:bg-brand-500/10">
                        {time12(s)}
                      </button>
                    ))}
                  </div>
                  {doctor.availability.length === 0 && <p className="text-sm text-ink-2">No free slots in the next 10 days.</p>}
                </>
              )}

              {step === 2 && (
                <form
                  id="booking-form"
                  onSubmit={(e) => {
                    e.preventDefault();
                    confirm();
                  }}
                  className="grid gap-4"
                >
                  <label className="grid gap-1.5 text-sm font-semibold text-ink">
                    Full name
                    <input required minLength={2} value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} autoComplete="name" className="rounded-2xl border border-line bg-surface px-4 py-3 font-normal outline-none focus:border-brand-500" />
                  </label>
                  <label className="grid gap-1.5 text-sm font-semibold text-ink">
                    Email or phone
                    <input required value={form.contact} onChange={(e) => setForm({ ...form, contact: e.target.value })} autoComplete="email" placeholder="you@example.com or +91…" className="rounded-2xl border border-line bg-surface px-4 py-3 font-normal outline-none focus:border-brand-500" />
                  </label>
                  <label className="grid gap-1.5 text-sm font-semibold text-ink">
                    What would you like to discuss? <span className="font-normal text-ink-3">(optional)</span>
                    <textarea rows={3} maxLength={400} value={form.reason} onChange={(e) => setForm({ ...form, reason: e.target.value })} placeholder="e.g. irregular periods for 6 months" className="resize-none rounded-2xl border border-line bg-surface px-4 py-3 font-normal outline-none focus:border-brand-500" />
                  </label>
                  {result && (
                    <label className="flex items-start gap-3 rounded-2xl bg-surface-2 p-3 text-sm text-ink-2">
                      <input type="checkbox" checked={shareResult} onChange={(e) => setShareResult(e.target.checked)} className="mt-1 h-4 w-4 accent-brand-600" />
                      Share my screening estimate ({pct(result.probability)}) with the clinician.
                    </label>
                  )}
                  <p className="text-xs text-ink-3">Demo only: clinicians are fictional and no real appointment is made. Details are saved on this computer's server only.</p>
                </form>
              )}

              {step === 3 && done && (
                <div className="py-4 text-center">
                  <motion.div initial={{ scale: 0 }} animate={{ scale: 1 }} transition={{ type: "spring", stiffness: 260, damping: 14 }} className="mx-auto grid h-20 w-20 place-items-center rounded-full bg-emerald-100 text-emerald-600 dark:bg-emerald-500/15 dark:text-emerald-300">
                    <CalendarCheck2 size={38} />
                  </motion.div>
                  <h3 className="mt-5 text-2xl font-extrabold text-ink">See you soon, {done.name.split(" ")[0]}!</h3>
                  <p className="mt-2 text-ink-2">
                    {done.mode === "video" ? "Video consultation" : "In-person visit"} with <strong className="text-ink">{done.doctor.name}</strong>
                  </p>
                  <div className="mx-auto mt-5 grid max-w-sm gap-2 rounded-2xl bg-surface-2 p-4 text-left text-sm">
                    <div className="flex items-center gap-2 text-ink"><Clock size={15} className="text-brand-600 dark:text-brand-300" /> {done.when}</div>
                    <div className="flex items-center gap-2 text-ink"><BadgeCheck size={15} className="text-brand-600 dark:text-brand-300" /> Booking ref <span className="font-mono font-bold">{done.id}</span></div>
                  </div>
                </div>
              )}
            </div>

            {(step === 2 || step === 3) && (
              <div className="flex justify-end gap-3 border-t border-line px-5 py-4">
                {step === 2 ? (
                  <Button type="submit" form="booking-form" disabled={saving}>
                    {saving && <Loader2 size={16} className="animate-spin" />} Confirm booking
                  </Button>
                ) : (
                  <>
                    <Button variant="secondary" onClick={() => done && downloadIcs(done)}>
                      <CalendarPlus size={16} /> Add to calendar
                    </Button>
                    <Button onClick={closeBooking}>Done</Button>
                  </>
                )}
              </div>
            )}
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

export function DoctorCard({ doctor, onBook }: { doctor: Doctor; onBook: () => void }) {
  return (
    <div className="card flex h-full flex-col p-5">
      <div className="flex items-start gap-4">
        <DoctorAvatar doctor={doctor} size={60} />
        <div className="min-w-0">
          <h3 className="font-extrabold text-ink">{doctor.name}</h3>
          <p className="text-xs text-ink-3">{doctor.title}</p>
          <div className="mt-1.5 flex flex-wrap items-center gap-2">
            <span className="rounded-full bg-brand-100 px-2.5 py-0.5 text-xs font-bold text-brand-700 dark:bg-brand-500/20 dark:text-brand-200">{doctor.specialty}</span>
            <Stars rating={doctor.rating} reviews={doctor.reviews} />
          </div>
        </div>
      </div>
      <p className="mt-4 text-sm leading-relaxed text-ink-2">{doctor.bio}</p>
      <dl className="mt-4 grid grid-cols-2 gap-3 text-xs">
        <div className="rounded-xl bg-surface-2 p-2.5">
          <dt className="text-ink-3">Experience</dt>
          <dd className="mt-0.5 font-bold text-ink">{doctor.experience_years} years</dd>
        </div>
        <div className="rounded-xl bg-surface-2 p-2.5">
          <dt className="text-ink-3">Consultation</dt>
          <dd className="mt-0.5 font-bold text-ink">₹{doctor.fee_inr}</dd>
        </div>
      </dl>
      <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-ink-2">
        <span className="inline-flex items-center gap-1"><Languages size={13} /> {doctor.languages.join(", ")}</span>
        <span className="inline-flex items-center gap-1">{doctor.modes.includes("video") && <Video size={13} />}{doctor.modes.includes("in-person") && <MapPin size={13} />} {doctor.modes.join(" · ")}</span>
      </div>
      <p className="mt-2 text-xs text-ink-3">Focus: {doctor.focus}</p>
      <div className="mt-auto flex items-center justify-between gap-3 border-t border-line pt-4">
        <div className="text-xs">
          <div className="text-ink-3">Next available</div>
          <div className="font-bold text-emerald-700 dark:text-emerald-300">{doctor.next_available}</div>
        </div>
        <Button onClick={onBook} className="px-4">
          <CalendarPlus size={15} /> Book
        </Button>
      </div>
    </div>
  );
}
