import clsx from "clsx";
import { ShieldCheck } from "lucide-react";
import { motion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { api, type Doctor } from "../lib/api";
import { useStore } from "../lib/store";
import { DoctorCard } from "../components/Booking";
import { Notice, PageHeader, Skeleton } from "../components/ui";

export default function Doctors() {
  const { openBooking } = useStore();
  const [doctors, setDoctors] = useState<Doctor[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState("All");
  useEffect(() => {
    api.doctors().then(setDoctors).catch((e: Error) => setError(e.message));
  }, []);
  const specialties = useMemo(() => ["All", ...new Set((doctors ?? []).map((d) => d.specialty))], [doctors]);
  const shown = (doctors ?? []).filter((d) => filter === "All" || d.specialty === filter);

  return (
    <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6 sm:py-14">
      <PageHeader eyebrow="Consultations" title="Talk to a PCOS specialist">
        PCOS is best managed by a small team. Pick the clinician that fits what you need, then book a video or in-person consultation in under a minute.
      </PageHeader>
      <Notice className="mb-6">
        <ShieldCheck size={18} className="shrink-0" />
        <span>
          <strong className="text-ink">Demo directory:</strong> these clinicians are fictional profiles created for this academic project, and bookings are stored locally. No real appointment is made.
        </span>
      </Notice>
      <div className="mb-6 flex flex-wrap gap-2" role="tablist" aria-label="Filter by specialty">
        {specialties.map((s) => (
          <button
            key={s}
            type="button"
            role="tab"
            aria-selected={filter === s}
            onClick={() => setFilter(s)}
            className={clsx("rounded-full border px-4 py-2 text-sm font-semibold transition", filter === s ? "border-brand-600 bg-brand-600 text-white dark:border-brand-500 dark:bg-brand-500" : "border-line bg-surface text-ink-2 hover:text-ink")}
          >
            {s}
          </button>
        ))}
      </div>
      {error && <Notice tone="error">{error}</Notice>}
      {!doctors && !error && (
        <div className="grid gap-5 md:grid-cols-2 lg:grid-cols-3">
          {[0, 1, 2].map((i) => <Skeleton key={i} className="h-80" />)}
        </div>
      )}
      <div className="grid gap-5 md:grid-cols-2 lg:grid-cols-3">
        {shown.map((d, i) => (
          <motion.div key={d.id} initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: i * 0.05 }}>
            <DoctorCard doctor={d} onBook={() => openBooking(d.id)} />
          </motion.div>
        ))}
      </div>
    </div>
  );
}
