# WEBSITE — OvaSense web app

A React front end and FastAPI back end that bring the four modules together for an end user:

| Page | What it does |
|---|---|
| **Home** | Overview, live model metrics, "Meet Aria", the four modules |
| **Assessment** | 7-step questionnaire for the 41 model inputs, all optional. BMI, waist-to-hip and FSH/LH are auto-calculated. |
| **Result** | Probability gauge, an integrated-gradients factor chart (which answers raised or lowered the estimate), next steps |
| **Talk to Aria** | Video-call-style page: Aria's animated face, hands-free voice conversation, transcript with inspectable tool calls |
| **Doctors** | Demo directory of clinicians (fictional) with experience, languages, fees and live availability |
| **Book** | 3-step booking (clinician → time → details), confirmation and an `.ics` calendar file |
| **Profile** | Sample user "Diya" (fictional): story, goals, concerns, cycle-length chart, lifestyle, preferences, saved assessment, and "Ask Aria" shortcuts. Signing in personalises Aria. |
| **Research** | Test metrics with bootstrap CIs, confusion matrix, baselines, leakage ablation, calibration curve, synthetic-data utility |
| **Floating Aria** | Chat bubble on every page, with call mode and a booking shortcut |

## Run

```powershell
# 1. Build the front end once (Node 18+)
cd WEBSITE/frontend
npm install
npm run build
cd ../..

# 2. Start the server (serves the built site + API)
pip install -r requirements.txt -r AGENTIC_AI/requirements.txt
python WEBSITE/backend/server.py          # http://127.0.0.1:8000   (API docs: /api/docs)
```

For front-end development with hot reload, run the server and then `npm run dev` in `WEBSITE/frontend` (port 5173; `/api` is proxied to 8000).

## Aria: the assistant

* **Name and face.** Aria is drawn in SVG (`frontend/src/components/AriaAvatar.tsx`). She blinks at random 2–6 s intervals (sometimes twice), her eyes follow your cursor and drift when idle, and she breathes. She raises her brows when listening, glances up while thinking, and moves her lips in time with her speech.
* **Live voice, free.** Uses the browser's Web Speech API (`frontend/src/lib/voice.ts`): speech-to-text in Chrome, Edge and Safari, and text-to-speech everywhere. She picks a natural English female voice where the OS has one (Indian English first). No API keys, no cloud speech service. Press **Start talking**: she greets you, listens, answers out loud, then listens again until you end the call.
* **Brains.** Replies come from the LFM3 agent (`AGENTIC_AI/`). If the LLM server isn't running, Aria automatically switches to **quick mode**: deterministic intent routing over the same tools and answer templates. The site therefore always works, and every number still comes from the real model.
* **Honesty.** Aria says she is an AI and not a doctor if asked, never gives medication advice, and routes urgent symptoms to emergency care.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Model and LLM status |
| GET | `/api/catalog` | Input schema, labels, units, categories |
| POST | `/api/predict` | Probability + explanation; starts a chat session holding the answers |
| POST | `/api/chat` | Aria reply + tool trace + `mode` (`lfm3`/`offline`) + `actions` (e.g. `open_booking`) |
| GET | `/api/doctors` | Clinicians with free slots for the next 10 days |
| POST | `/api/appointments` | Book a slot (validated; double booking prevented) |
| GET | `/api/profiles`, `/api/profiles/{id}` | Sample user profiles |
| POST | `/api/profiles/{id}/start` | Sign in as a profile: scores its saved assessment and personalises the chat session |
| POST | `/api/profiles/clear` | Sign out (clears profile and answers from the session) |
| GET | `/api/model`, `/api/research` | Model card and Phase 3.6 experiment results |

## Privacy

Answers are held in the browser tab (sessionStorage) and in server memory for the chat session only. MLOps logging records only the outcome (label, probability, latency). Demo bookings, which contain a name and contact detail, are written to `WEBSITE/backend/data/appointments.jsonl` on the local machine only, and that folder is gitignored.

## Tests

```powershell
python -m pytest WEBSITE/backend/tests AGENTIC_AI/tests
cd WEBSITE/frontend; npm run build     # includes a strict TypeScript check
```
