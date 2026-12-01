import clsx from "clsx";
import { motion } from "motion/react";
import { useEffect, useId, useRef, useState, type MutableRefObject } from "react";

export type AriaMood = "idle" | "listening" | "thinking" | "speaking";

/**
 * Aria's face: blinks at natural random intervals, follows the pointer with her eyes,
 * breathes, raises her brows when listening, glances up while thinking and moves her
 * lips from a live "mouth level" (0..1) while speaking.
 */
export default function AriaAvatar({
  mood = "idle",
  mouth,
  size = 240,
  className,
  ring = true,
}: {
  mood?: AriaMood;
  mouth?: MutableRefObject<number>;
  size?: number;
  className?: string;
  ring?: boolean;
}) {
  const uid = useId().replace(/:/g, "");
  const svgRef = useRef<SVGSVGElement>(null);
  const mouthInner = useRef<SVGPathElement>(null);
  const mouthTop = useRef<SVGPathElement>(null);
  const mouthBottom = useRef<SVGPathElement>(null);
  const teeth = useRef<SVGRectElement>(null);
  const [blink, setBlink] = useState(false);
  const [gaze, setGaze] = useState({ x: 0, y: 0 });

  // Natural blinking: every 2-6 s, ~20% chance of a double blink.
  useEffect(() => {
    const timers = new Set<number>();
    const later = (fn: () => void, ms: number) => {
      const id = window.setTimeout(() => {
        timers.delete(id);
        fn();
      }, ms);
      timers.add(id);
    };
    const schedule = () => {
      later(() => {
        setBlink(true);
        later(() => setBlink(false), 130);
        if (Math.random() < 0.2) {
          later(() => setBlink(true), 260);
          later(() => setBlink(false), 390);
        }
        schedule();
      }, 2000 + Math.random() * 4000);
    };
    schedule();
    return () => timers.forEach((id) => window.clearTimeout(id));
  }, []);

  // Eyes follow the pointer; drift gently when the pointer is still.
  useEffect(() => {
    let last = Date.now();
    let frame = 0;
    const onMove = (e: PointerEvent) => {
      last = Date.now();
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        const box = svgRef.current?.getBoundingClientRect();
        if (!box) return;
        const dx = e.clientX - (box.left + box.width / 2);
        const dy = e.clientY - (box.top + box.height * 0.45);
        const d = Math.hypot(dx, dy) || 1;
        const reach = Math.min(1, d / 300);
        setGaze({ x: (dx / d) * 3.2 * reach, y: (dy / d) * 2 * reach });
      });
    };
    const drift = window.setInterval(() => {
      if (Date.now() - last > 3500) setGaze({ x: (Math.random() - 0.5) * 3, y: (Math.random() - 0.5) * 1.4 });
    }, 2600);
    window.addEventListener("pointermove", onMove);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.clearInterval(drift);
      cancelAnimationFrame(frame);
    };
  }, []);

  // Lip sync: update the mouth paths every frame without re-rendering React.
  useEffect(() => {
    let frame = 0;
    const draw = () => {
      const open = Math.max(0, Math.min(1, mouth?.current ?? 0));
      const o = open * 9;
      const w = 15 - open * 2.5; // lips narrow slightly as the mouth opens
      const L = 120 - w, R = 120 + w, y = 147;
      const c = y - 2.2 + open * 1.2; // smile: corners sit above the centre, relaxing as she talks
      mouthInner.current?.setAttribute("d", `M${L} ${c} Q120 ${y + 1.6 - o * 0.15} ${R} ${c} Q120 ${y + 3.2 + o * 1.7} ${L} ${c} Z`);
      mouthTop.current?.setAttribute("d", `M${L - 1} ${c - 0.4} Q${120 - w / 2} ${y - 1.6} 120 ${y - 0.4} Q${120 + w / 2} ${y - 1.6} ${R + 1} ${c - 0.4}`);
      mouthBottom.current?.setAttribute("d", `M${L} ${c + 0.3} Q120 ${y + 5 + o * 1.7} ${R} ${c + 0.3}`);
      if (teeth.current) {
        teeth.current.setAttribute("opacity", open > 0.3 ? "0.95" : "0");
        teeth.current.setAttribute("x", String(L + 4));
        teeth.current.setAttribute("width", String(2 * w - 8));
      }
      frame = requestAnimationFrame(draw);
    };
    frame = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(frame);
  }, [mouth]);

  const look = mood === "thinking" ? { x: 2.6, y: -2.2 } : gaze;
  const brow = mood === "listening" ? -2.5 : mood === "thinking" ? -1.2 : 0;
  const tilt = mood === "listening" ? -3 : look.x * 0.5;

  return (
    <div className={clsx("relative inline-grid place-items-center", className)} style={{ width: size, height: size }}>
      {ring && (
        <>
          <motion.span
            aria-hidden="true"
            className="absolute inset-0 rounded-full"
            animate={
              mood === "listening"
                ? { boxShadow: ["0 0 0 0px rgb(20 184 166 / 0.45)", "0 0 0 18px rgb(20 184 166 / 0)"] }
                : mood === "speaking"
                  ? { boxShadow: ["0 0 0 0px rgb(133 73 242 / 0.4)", "0 0 0 14px rgb(133 73 242 / 0)"] }
                  : { boxShadow: "0 0 0 0px rgb(0 0 0 / 0)" }
            }
            transition={{ duration: mood === "speaking" ? 0.9 : 1.3, repeat: mood === "listening" || mood === "speaking" ? Infinity : 0 }}
          />
          {mood === "thinking" && (
            <motion.span
              aria-hidden="true"
              className="absolute -inset-1 rounded-full border-2 border-dashed border-brand-400/70"
              animate={{ rotate: 360 }}
              transition={{ duration: 6, repeat: Infinity, ease: "linear" }}
            />
          )}
        </>
      )}
      <svg ref={svgRef} viewBox="0 0 240 240" width={size} height={size} role="img" aria-label={`Aria, AI assistant${mood !== "idle" ? `, ${mood}` : ""}`} className="relative">
        <defs>
          <radialGradient id={`bg${uid}`} cx="50%" cy="35%" r="75%">
            <stop offset="0%" stopColor="#f3e8ff" />
            <stop offset="60%" stopColor="#ddd0fb" />
            <stop offset="100%" stopColor="#b9a4f3" />
          </radialGradient>
          <linearGradient id={`skin${uid}`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#f2c9a7" />
            <stop offset="100%" stopColor="#e2ad88" />
          </linearGradient>
          <linearGradient id={`hair${uid}`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#3a2420" />
            <stop offset="100%" stopColor="#241513" />
          </linearGradient>
          <linearGradient id={`top${uid}`} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#8549f2" />
            <stop offset="100%" stopColor="#5321a6" />
          </linearGradient>
          <clipPath id={`clip${uid}`}>
            <circle cx="120" cy="120" r="120" />
          </clipPath>
          <clipPath id={`eyeL${uid}`}>
            <path d="M88.5 113 Q101 100.5 113.5 113 Q101 123 88.5 113 Z" />
          </clipPath>
          <clipPath id={`eyeR${uid}`}>
            <path d="M126.5 113 Q139 100.5 151.5 113 Q139 123 126.5 113 Z" />
          </clipPath>
          <clipPath id={`mouth${uid}`}>
            <path d="M100 140 H140 V170 H100 Z" />
          </clipPath>
        </defs>
        <g clipPath={`url(#clip${uid})`}>
          <circle cx="120" cy="120" r="120" fill={`url(#bg${uid})`} />
          <motion.g animate={{ y: [0, -1.6, 0] }} transition={{ duration: 4.2, repeat: Infinity, ease: "easeInOut" }}>
            {/* shoulders */}
            <path d="M28 240 C34 196 74 182 120 182 C166 182 206 196 212 240 Z" fill={`url(#top${uid})`} />
            <path d="M102 182 L120 206 L138 182 Z" fill={`url(#skin${uid})`} />
            <path d="M104 150 H136 V186 Q120 194 104 186 Z" fill="#d99f7c" />
            <motion.g animate={{ rotate: tilt }} style={{ originX: "120px", originY: "150px" }} transition={{ type: "spring", stiffness: 60, damping: 14 }}>
              {/* hair (back) */}
              <path d="M62 128 C54 66 88 36 120 36 C152 36 186 66 178 128 C182 160 186 186 172 198 L68 198 C54 186 58 160 62 128 Z" fill={`url(#hair${uid})`} />
              {/* ears + earrings */}
              <ellipse cx="73" cy="120" rx="7" ry="11" fill="#e2ad88" />
              <ellipse cx="167" cy="120" rx="7" ry="11" fill="#e2ad88" />
              <circle cx="73" cy="135" r="2.6" fill="#f5c451" />
              <circle cx="167" cy="135" r="2.6" fill="#f5c451" />
              {/* face */}
              <path d="M76 108 C76 76 96 60 120 60 C144 60 164 76 164 108 C164 140 146 168 120 168 C94 168 76 140 76 108 Z" fill={`url(#skin${uid})`} />
              {/* cheeks */}
              <circle cx="92" cy="133" r="9" fill="#ef7f86" opacity="0.22" />
              <circle cx="148" cy="133" r="9" fill="#ef7f86" opacity="0.22" />
              {/* fringe */}
              <path d="M74 112 C68 68 96 48 124 50 C154 52 174 74 166 112 C160 90 146 76 128 72 C116 86 96 96 74 112 Z" fill={`url(#hair${uid})`} />
              {/* brows */}
              <motion.g animate={{ y: brow }} transition={{ type: "spring", stiffness: 120, damping: 12 }}>
                <path d="M89 98 Q99 91.5 111 95.5" stroke="#2a1916" strokeWidth="2.6" strokeLinecap="round" fill="none" />
                <path d="M129 95.5 Q141 91.5 151 98" stroke="#2a1916" strokeWidth="2.6" strokeLinecap="round" fill="none" />
              </motion.g>
              {/* eyes */}
              {[
                { cx: 101, clip: `eyeL${uid}`, lid: "M87.5 113 Q101 100 114.5 112.5 M87.5 113 L85 110.5" },
                { cx: 139, clip: `eyeR${uid}`, lid: "M125.5 112.5 Q139 100 152.5 113 M152.5 113 L155 110.5" },
              ].map((e) => (
                <g key={e.cx}>
                  <g clipPath={`url(#${e.clip})`}>
                    <rect x={e.cx - 12} y="102" width="24" height="20" fill="#fffdfb" />
                    <g style={{ transform: `translate(${look.x}px, ${look.y}px)`, transition: "transform 140ms ease-out" }}>
                      <circle cx={e.cx} cy="112.5" r="6" fill="#6b4330" />
                      <circle cx={e.cx} cy="112.5" r="6" fill="none" stroke="#3d2418" strokeWidth="0.8" />
                      <circle cx={e.cx} cy="112.5" r="2.8" fill="#1a0f0a" />
                      <circle cx={e.cx - 1.8} cy="110.4" r="1.6" fill="white" />
                      <circle cx={e.cx + 2} cy="114.4" r="0.7" fill="white" opacity="0.8" />
                    </g>
                    {/* eyelid: rests above the eye, slides down over it to blink */}
                    <motion.rect
                      x={e.cx - 14}
                      y="86"
                      width="28"
                      height="16"
                      fill="#e9b996"
                      initial={false}
                      animate={{ y: blink ? 17 : 0 }}
                      transition={{ duration: 0.07, ease: "easeIn" }}
                    />
                  </g>
                  <motion.path
                    d={e.lid}
                    stroke="#2a1916"
                    strokeWidth="1.9"
                    fill="none"
                    strokeLinecap="round"
                    initial={false}
                    animate={{ y: blink ? 5.5 : 0 }}
                    transition={{ duration: 0.07, ease: "easeIn" }}
                  />
                </g>
              ))}
              {/* nose */}
              <path d="M119 117 Q116 129 119.5 132 Q122.5 133.5 125 131" stroke="#c98d6c" strokeWidth="2" fill="none" strokeLinecap="round" />
              {/* mouth (paths driven by the lip-sync loop) */}
              <path ref={mouthInner} fill="#6d2632" />
              <g clipPath={`url(#mouth${uid})`}>
                <rect ref={teeth} y="147" height="3.2" rx="1.2" fill="white" opacity="0" />
              </g>
              <path ref={mouthTop} stroke="#c45a68" strokeWidth="2.4" fill="none" strokeLinecap="round" />
              <path ref={mouthBottom} stroke="#c45a68" strokeWidth="2.6" fill="none" strokeLinecap="round" />
            </motion.g>
          </motion.g>
        </g>
      </svg>
    </div>
  );
}
