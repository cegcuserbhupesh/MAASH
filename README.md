# MAASH - Multilingual Frontline Voice Copilot

MAASH is a prototype voice copilot for frontline staff. It is designed to help
staff understand customer requests in English, Tamil, Hindi, Kannada,
Malayalam, and Telugu; retrieve mock order/policy context; draft support
responses; and keep consequential ticket creation behind staff confirmation.

> **Hack2Skill / Built with Gemini prototype.** This is a demonstration, not a
> production customer-support system. It uses synthetic sample data. Do not
> submit real customer information or credentials.

## Prototype

- Final prototype presentation: [`docs/MAASH-Prototype.pdf`](docs/MAASH-Prototype.pdf)
- 120-second edited demo recording: [`demo/MAASH-Prototype-Demo-120sec.mp4`](demo/MAASH-Prototype-Demo-120sec.mp4)

The hosted application serves the web UI and API from one FastAPI service.
Browser speech recognition/audio support depends on browser and language-pack
availability; use HTTPS and grant microphone access for the best demo.

## Run locally

Requirements: Python 3.12+ and a Gemini API key.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
Copy-Item .env.example .env
# Add your own GEMINI_API_KEY to the local .env; never commit it.
cd backend
uvicorn app:app --host 127.0.0.1 --port 16661 --reload
```

Open <http://127.0.0.1:16661/>. If using the old split local UI on port 16662,
set the backend's `MAASH_CORS_ORIGINS` to that exact origin and serve
`frontend/index.html` over HTTP (not `file://`).

The SQLite database and mock-order CSV are generated locally on first start;
they are intentionally ignored by Git. Demo seed orders use reserved
`example.com` addresses.

## Deploy on the EPEACE stage URL (Cloud Run + stage proxy)

The configured stage URL is `https://stage.epeace.in/maash/`. The service
runs on Cloud Run in the configured Google Cloud project; Nginx on the stage host proxies only
`/maash/` to that service. This avoids adding the Python/Gemini process to the
small-memory stage VM. Store `GEMINI_API_KEY` in Secret Manager, never in the
image or Git. Use a single region, minimum instances 0, and a small maximum
instance count to control usage.

This setup is intended for a short public prototype demo. Cloud Run and Gemini
charges are subject to the project billing account; set budgets/alerts and
review usage through December 31, 2026.

## Deploy a public judge demo (Render free)

1. Create a Render account and choose **New > Blueprint**.
2. Select this GitHub repository; Render detects [`render.yaml`](render.yaml).
3. Set `GEMINI_API_KEY` in the Render dashboard as a secret. Do not put it in
a commit or a public issue.
4. Deploy and wait for `/health` to pass. Use the generated
   `https://maash-ai-agent.onrender.com` URL (the exact service subdomain may
   vary if already taken).
5. Test the microphone, a multilingual turn, policy grounding, and the staff
   ticket approval flow from a phone and desktop browser.

The free Render service sleeps after 15 minutes without traffic and its first
wake can take about a minute. Its local filesystem is ephemeral, so the demo
SQLite data and tickets reset on sleep/redeploy/restart. That is acceptable for
a short prototype showcase; this is not durable hosting. Free-plan limits can
change, so check the Render dashboard and keep the Google Cloud/Gemini budget
alerts enabled through **December 31, 2026**.

## Public-demo safeguards

- The API key belongs only in Render's environment/secrets UI.
- `MAASH_DEMO_MODE=true` disables the SQL preview/write console and outbound
  SMTP delivery, hides interactive API docs, and enables request limits on
  Gemini-backed turns and ticket approvals.
- The hosted demo uses synthetic data and transient SQLite state.
- Do not expose the local SQL console or configure real customer email/SMTP
  credentials on the free demo.
- Google/Gemini usage may consume the Hack2Skill credits; monitor usage and
  configure billing alerts/quotas.

## Repository contents

- `backend/` - FastAPI API and Gemini orchestration/guardrail classes.
- `frontend/` - multilingual voice assistant UI.
- `console/` - local SQL sandbox UI; write/preview routes are disabled in demo mode.
- `data/policies_faqs.json` - demo policies/FAQ seed data.
- `docs/MAASH-Prototype.pdf` - final prototype submission document.
- `demo/` - compressed 120-second screen recording.
- `Dockerfile` / `.gcloudignore` - Cloud Run image and safe source-upload rules.
- `render.yaml` - Render Blueprint alternative for a temporary public demo.

Historical patch scripts, local databases/exports, credentials, and runtime
logs are intentionally excluded from this public repository.
