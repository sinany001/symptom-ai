# SymptomAI – Test Report

Date: 2026-12-15. Environment: macOS (Darwin 23.4), Python 3.11.5 (project `.venv`, scikit-learn 1.3.0), PostgreSQL 16 (Homebrew), Node 24.7, Ollama with `llama3.2:1b`.

All results below come from commands actually executed in this environment.

## Automated tests

| Suite | Command | Result |
|---|---|---|
| Python compile | `python -m compileall -q .` | PASS |
| Backend tests | `python -m pytest -v` | **72 passed**, 0 failed, 0 skipped |
| Frontend unit tests | `npm test` | **11 passed** |
| Frontend lint | `npm run lint` | 0 warnings, 0 errors |
| Frontend build | `npm run build` | PASS |

Backend test breakdown: 36 API integration tests against a real PostgreSQL test database (`symptom_ai_test`), 15 symptom-extractor tests, 15 risk-assessment tests, 4 AI-agent tests (Ollama mocked), 2 model-pipeline tests.

API integration tests cover: health/DB status, security headers, CORS allow/deny, registration (success, email normalisation, bcrypt hashing, duplicate 409, 8 validation cases), login (success, case-insensitive email, wrong password / unknown email give identical 401, rate limit 429), auth (missing/invalid/tampered tokens, token of a deleted user), prediction (persistence, confident training-style input, HIGH risk, Turkish input, gibberish → "Insufficient information", 5 validation cases, SQL-injection-like text stored safely), history (pagination, ordering, limits), per-user isolation, deletion, AI agent success/503, database outage → 503.

## Model verification

The shipped `symptom_pipeline_stage5.pkl` was re-evaluated on the same stratified 80/20 split (`random_state=42`): accuracy **0.9767**, weighted F1 **0.9768**, matching the documented values. Training-split accuracy 0.9777 (no sign of the model having been trained on the test split).

## Manual end-to-end checks (live servers)

Backend: `uvicorn main:app` on 127.0.0.1:8000 with the real `symptom_ai` database. Frontend: Vite dev server on 127.0.0.1:5173, driven in a browser.

| Workflow | Result |
|---|---|
| `curl` /health, /register, /login, /me, /predict, /analyses, no-token 401 | PASS |
| `/agent/extract` with real Ollama (`llama3.2:1b`) | PASS (≈5.7 s) |
| Browser: register with weak password → client-side error | PASS |
| Browser: register + automatic login | PASS |
| Browser: symptom analysis, result card, low-confidence warning, history entry | PASS |
| Browser: "Summarize with local AI" | PASS |
| Browser: delete history entry | PASS |
| Browser: session persists across reload | PASS |
| Browser: logout; wrong password message; correct login | PASS |
| Browser: Turkish high-risk input → HIGH | PASS |
| Browser: gibberish → "Insufficient information" | PASS |
| Browser: server 422 shown as readable text (was `[object Object]`) | PASS |
| Browser: tampered stored token → returned to login | PASS |
| Browser: 375 px mobile width, no horizontal overflow | PASS |

Test accounts created in the real database during these checks were deleted afterwards; the database was back to its original 5 users / 10 analyses.

## Health profile and minimum-symptom update (same day)

Added age/sex/height/weight profile, BMI, profile-aware risk rules and the rule that at least 3 recognised symptoms are required for a classification. New tests cover profile validation (partial profile, ranges, metres instead of cm, implausible BMI), `PUT /profile`, prediction blocked without a profile (400), 1–2 symptoms → no class, 3 symptoms → class, age/BMI changing the risk level, infant fever → HIGH, and the profile snapshot saved with each analysis.

Browser checks (live servers, real database): registration with profile, BMI shown; 2 symptoms → "Insufficient information" with explanation; 6 symptoms → class; risk-factor notes for a 72-year-old with BMI 31; account without a profile sees a warning and a disabled analyze button until the profile is saved; child profile hides the adult BMI category. Test accounts were deleted afterwards.

## Known limitations

- The classifier cannot use age, sex, height or weight (not present in the training data); they only affect the rule-based risk layer.
- Symptoms are counted with the dictionary, so symptoms missing from it do not count towards the minimum of 3.
- Classification quality on natural free text is much lower than the dataset metrics suggest; most free-text inputs are flagged `low_confidence`.
- The classifier is English-only; Turkish classification output is not meaningful (Turkish symptom extraction and risk rules do work).
- The `llama3.2:1b` model sometimes produces irrelevant follow-up questions.
- The login rate limiter is in-memory per process; logout does not revoke tokens server-side.
