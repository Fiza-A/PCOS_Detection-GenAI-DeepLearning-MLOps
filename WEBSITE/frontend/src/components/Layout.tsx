import clsx from "clsx";
import { CalendarPlus, Menu, Moon, Sun, UserRound, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useState } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";
import { useStore } from "../lib/store";
import BookingModal from "./Booking";
import ChatWidget from "./ChatWidget";

const NAV = [
  { to: "/", label: "Home", end: true },
  { to: "/assess", label: "Assessment" },
  { to: "/assistant", label: "Talk to Aria" },
  { to: "/doctors", label: "Doctors" },
  { to: "/profile", label: "Profile" },
  { to: "/research", label: "Research" },
  { to: "/about", label: "About" },
];

export function Logo() {
  return (
    <Link to="/" className="flex items-center gap-2.5 font-extrabold tracking-tight text-ink">
      <span className="grid h-9 w-9 place-items-center rounded-xl bg-gradient-to-br from-brand-600 via-fuchsia-600 to-teal-500 shadow-lg shadow-brand-600/30">
        <svg viewBox="0 0 24 24" className="h-5 w-5" fill="none" stroke="white" strokeWidth="2.4" aria-hidden="true">
          <circle cx="12" cy="12" r="6" />
          <circle cx="12" cy="12" r="1.6" fill="white" />
        </svg>
      </span>
      <span>
        Ova<span className="text-brand-600 dark:text-brand-300">Sense</span>
      </span>
    </Link>
  );
}

function ThemeToggle() {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"));
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    try {
      localStorage.setItem("pcos.theme", dark ? "dark" : "light");
    } catch {
      /* ignore */
    }
  }, [dark]);
  return (
    <button
      type="button"
      onClick={() => setDark((d) => !d)}
      aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}
      className="grid h-10 w-10 place-items-center rounded-full border border-line bg-surface text-ink-2 transition hover:text-ink"
    >
      {dark ? <Sun size={18} /> : <Moon size={18} />}
    </button>
  );
}

export default function Layout() {
  const [open, setOpen] = useState(false);
  const location = useLocation();
  const { openBooking, profile } = useStore();

  useEffect(() => {
    setOpen(false);
    window.scrollTo({ top: 0 });
  }, [location.pathname]);


  return (
    <div className="flex min-h-screen flex-col">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-lg focus:bg-surface focus:px-3 focus:py-2">
        Skip to content
      </a>
      <header className="glass sticky top-0 z-40 border-b border-line">
        <div className="mx-auto flex h-16 max-w-6xl items-center gap-4 px-4 sm:px-6">
          <Logo />
          <nav aria-label="Main" className="ml-auto hidden items-center gap-1 md:flex">
            {NAV.map((n) => (
              <NavLink
                key={n.to}
                to={n.to}
                end={n.end}
                className={({ isActive }) =>
                  clsx(
                    "relative rounded-full px-3.5 py-2 text-sm font-semibold transition",
                    isActive || (n.to === "/assess" && location.pathname === "/result") ? "text-brand-700 dark:text-brand-200" : "text-ink-2 hover:text-ink",
                  )
                }
              >
                {({ isActive }) => (
                  <>
                    {(isActive || (n.to === "/assess" && location.pathname === "/result")) && (
                      <motion.span layoutId="nav-pill" className="absolute inset-0 -z-10 rounded-full bg-brand-100 dark:bg-brand-500/20" transition={{ type: "spring", bounce: 0.2, duration: 0.45 }} />
                    )}
                    {n.label}
                  </>
                )}
              </NavLink>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-2 md:ml-2">
            <Link
              to="/profile"
              title={profile ? `Signed in as ${profile.name} (sample)` : "Try a sample profile"}
              className="flex items-center gap-2 rounded-full border border-line bg-surface py-1 pl-1 pr-3 text-sm font-semibold text-ink-2 transition hover:text-ink"
            >
              {profile ? (
                <span className="grid h-8 w-8 place-items-center rounded-full bg-gradient-to-br from-rose-400 via-fuchsia-500 to-brand-600 text-xs font-extrabold text-white">
                  {profile.name.split(" ").map((w) => w[0]).slice(0, 2).join("")}
                </span>
              ) : (
                <span className="grid h-8 w-8 place-items-center rounded-full bg-surface-2 text-ink-3">
                  <UserRound size={16} />
                </span>
              )}
              <span className="hidden lg:inline">{profile ? profile.preferred_name : "Sign in"}</span>
            </Link>
            <button
              type="button"
              onClick={() => openBooking()}
              className="hidden items-center gap-1.5 rounded-full bg-brand-600 px-4 py-2 text-sm font-bold text-white shadow-md shadow-brand-600/25 transition hover:bg-brand-700 sm:inline-flex dark:bg-brand-500"
            >
              <CalendarPlus size={15} /> Book
            </button>
            <ThemeToggle />
            <button
              type="button"
              className="grid h-10 w-10 place-items-center rounded-full border border-line bg-surface text-ink md:hidden"
              aria-label={open ? "Close menu" : "Open menu"}
              aria-expanded={open}
              onClick={() => setOpen((o) => !o)}
            >
              {open ? <X size={18} /> : <Menu size={18} />}
            </button>
          </div>
        </div>
        <AnimatePresence>
          {open && (
            <motion.nav
              aria-label="Mobile"
              initial={{ height: 0, opacity: 0 }}
              animate={{ height: "auto", opacity: 1 }}
              exit={{ height: 0, opacity: 0 }}
              className="overflow-hidden border-t border-line md:hidden"
            >
              <div className="flex flex-col gap-1 px-4 py-3">
                {NAV.map((n) => (
                  <NavLink
                    key={n.to}
                    to={n.to}
                    end={n.end}
                    className={({ isActive }) =>
                      clsx("rounded-xl px-4 py-3 text-base font-semibold", isActive ? "bg-brand-100 text-brand-700 dark:bg-brand-500/20 dark:text-brand-200" : "text-ink-2")
                    }
                  >
                    {n.label}
                  </NavLink>
                ))}
                <button type="button" onClick={() => openBooking()} className="mt-1 inline-flex items-center justify-center gap-2 rounded-xl bg-brand-600 px-4 py-3 text-base font-bold text-white dark:bg-brand-500">
                  <CalendarPlus size={18} /> Book consultation
                </button>
              </div>
            </motion.nav>
          )}
        </AnimatePresence>
      </header>

      <main id="main" className="flex-1">
        <Outlet />
      </main>

      <footer className="border-t border-line">
        <div className="mx-auto flex max-w-6xl flex-col gap-6 px-4 py-10 sm:px-6 md:flex-row md:items-start md:justify-between">
          <div className="max-w-sm">
            <Logo />
            <p className="mt-3 text-sm leading-relaxed text-ink-3">
              An academic project covering the ML lifecycle: synthetic data, a deep-learning classifier, MLOps governance and an agentic AI assistant.
            </p>
          </div>
          <div className="grid grid-cols-2 gap-x-12 gap-y-2 text-sm">
            {NAV.map((n) => (
              <Link key={n.to} to={n.to} className="text-ink-2 hover:text-ink">
                {n.label}
              </Link>
            ))}
            <a href="/api/docs" className="text-ink-2 hover:text-ink">
              API docs
            </a>
          </div>
        </div>
        <div className="border-t border-line">
          <p className="mx-auto max-w-6xl px-4 py-4 text-xs text-ink-3 sm:px-6">
            Not a medical device. Results are screening estimates from a research model and are not a diagnosis.
          </p>
        </div>
      </footer>
      <ChatWidget />
      <BookingModal />
    </div>
  );
}
