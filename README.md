# SymptomAI

SymptomAI is an educational graduation-project prototype for symptom text classification and preliminary risk guidance. It combines:

- a **Stage 5 TF-IDF + LinearSVC** scikit-learn pipeline (54 classes),
- a rule-based **symptom extractor** (English and basic Turkish, with negation handling),
- a rule-based **risk assessment** layer (LOW / MEDIUM / HIGH, with red-flag and crisis rules) that also uses the user's **age, sex, height and weight**,
- a **minimum-symptom rule**: one or two symptoms are never enough for a model classification (at least 3 recognised symptoms are required),
- a **FastAPI** backend with token authentication,
- **PostgreSQL** storage for users and analysis history,
- a **React + Vite** frontend,
- an optional **SymptomAI Agent** (Ollama, Llama 3.2) that organises a symptom description into validated structured fields, asks follow-up questions and updates its summary from the user's answers, with deterministic guardrails against invented details and medical advice.

> **Medical safety notice:** SymptomAI is not a medical device and does not diagnose, rule out, or treat disease. The dataset and model have not been clinically validated. Predictions are experimental classifications only. A low risk label does not mean that a person is safe. Users with severe, sudden, or worsening symptoms should seek appropriate medical care.

## Architecture

```text
Browser (React, Vite :5173)
   │  fetch + Bearer token
   ▼
FastAPI (main.py, :8000)
   ├── symptom_extractor.py + symptom_dictionary.py  → detected symptoms
   ├── models/symptom_pipeline_stage5.pkl            → classification + top-3 + confidence flag
   ├── risk_assessment.py                            → LOW / MEDIUM / HIGH guidance
   ├── ai_agent.py  ──► Ollama (optional, :11434)    → structured summary + follow-up turn
   │                    └─ guardrails (uses symptom_extractor)
   └── database.py  ──► PostgreSQL (symptom_ai)      → users, analyses
```

## Project structure

```text
symptom-ai-validated/
├── main.py                 FastAPI application (all API endpoints)
├── database.py             PostgreSQL connection + idempotent schema setup/upgrade
├── db_init.py              CLI wrapper: python db_init.py
├── ai_agent.py             SymptomAI Agent: prompts, Ollama call, guardrails, follow-up turn
├── evaluate_agent.py       Agent evaluation (prompt versions × guardrails)
├── evaluation/             Agent test cases and evaluation results
├── report/                 Final project report and figures
├── symptom_extractor.py    Dictionary-based symptom extraction with negation
├── symptom_dictionary.py   English + Turkish symptom phrases
├── risk_assessment.py      Rule-based risk levels
├── models/                 Trained models (Stage 5 pipeline is the one in use)
├── data/                   Datasets used to build and train the models
├── tests/                  Backend tests (pytest)
├── frontend/               React + Vite app (src/App.jsx, src/api.js, tests in src/__tests__)
├── train_stage5_model.py   Re-trains the Stage 5 pipeline
└── *.py (others)           Earlier-stage research/analysis scripts (not used by the app)
```

## Requirements

- Python **3.11**
- Node.js 20.19+ or 22.12+ (tested with Node 24)
- PostgreSQL (tested with PostgreSQL 16)
- Ollama — optional, only for the "Summarize with local AI" feature

The serialized Stage 5 model was created with **scikit-learn 1.3.0**; `requirements.txt` pins that version. Loading it with a different version may produce warnings or wrong results.

## 1. Backend setup

From the project root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

Generate a random authentication secret and paste it into `.env` as `SECRET_KEY=...`:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Never share or commit `.env` (it is in `.gitignore`).

Check the database settings in `.env` (`DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_HOST`, `DB_PORT`). If the database does not exist yet, create it:

```bash
createdb symptom_ai
```

Create (or upgrade) the tables:

```bash
python db_init.py
```

`db_init.py` is idempotent and safe to re-run. It also upgrades databases created by earlier versions of this project (it widens `users.email` and `analyses.classification` and adds an index) without deleting data. The API runs the same step automatically at startup.

## 2. Start the backend

```bash
source .venv/bin/activate
uvicorn main:app --reload
```

- API: http://127.0.0.1:8000
- Health check (model + database): http://127.0.0.1:8000/health
- Interactive API docs: http://127.0.0.1:8000/docs

## 3. Start the frontend

In a second terminal:

```bash
cd frontend
cp .env.example .env
npm ci
npm run dev
```

Open http://localhost:5173. The frontend reads the API address from `VITE_API_URL` in `frontend/.env` (default `http://127.0.0.1:8000`). If you open the frontend on a different origin, add it to `ALLOWED_ORIGINS` in the backend `.env`.

Production build: `npm run build` (output in `frontend/dist/`).

## 4. Optional: local AI summary (Ollama)

```bash
ollama pull llama3.2:1b
ollama serve
```

The model is configured with `OLLAMA_MODEL` in `.env`, the prompt with `AGENT_PROMPT_VERSION` (`v1_baseline`, `v2_rules` or `v3_few_shot`, default `v3_few_shot`). If Ollama is not running, everything else still works and the UI shows a clear "AI agent unavailable" message.

How the agent works:

1. The description is sent to the local model with the system prompt and the `SymptomInformation` JSON schema (temperature 0). Pydantic validates the reply.
2. Deterministic **guardrails** check the reply against the user's own words: symptoms not in the text or negated ("no fever") are removed, symptoms the rule-based extractor found are added, duration and severity must be stated by the user, questions about details already given are dropped, missing duration/severity questions are added, and diagnosis or medication advice is removed. Every change is listed in `guardrail_actions` and shown in the UI under "Safety checks applied".
3. The UI shows the follow-up questions as a form. `POST /agent/follow-up` sends the original description plus the answers; only the user's answers (and a question answered "yes") count as evidence.

### Agent evaluation

```bash
python evaluate_agent.py --runs 2
```

Runs the 24 cases in `evaluation/agent_test_cases.json` (English, Turkish, negation, vague, prompt-injection) for each prompt version, scores the raw model output and the guardrailed output, and writes `evaluation/results/`. Ollama must be running. See the final report in `report/` for the results.

## 5. Tests

Backend (from the project root, virtual environment active, PostgreSQL running):

```bash
python -m pytest -v
```

The API tests run against a **separate database** (`symptom_ai_test` by default, override with the `TEST_DB_NAME` environment variable) which is created automatically and emptied before each test. Your real `symptom_ai` data is never touched. If PostgreSQL is not reachable, the database tests are skipped and the unit tests still run.

Frontend:

```bash
cd frontend
npm test        # unit tests (Vitest)
npm run lint    # oxlint
npm run build   # production build
```

## API endpoints

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| GET | `/` | – | API information |
| GET | `/health` | – | Model and database status |
| POST | `/register` | – | Create account (201). Password: 8–72 bytes, at least one letter and one number. Optional profile: `age`, `sex`, `height_cm`, `weight_kg` (all or none) |
| POST | `/login` | – | Returns a bearer token (valid 24 h). Rate-limited after 5 failed attempts per email/IP in 15 min (429) |
| GET | `/me` | Bearer | Current user with profile, `bmi`, `bmi_category`, `profile_complete` |
| PUT | `/profile` | Bearer | Set age (0–120), sex (`female`/`male`/`other`), height (40–250 cm), weight (2–350 kg) |
| POST | `/predict` | Bearer | Requires a complete profile (400 otherwise). Classification (only with ≥3 symptoms), top-3 classes, low-confidence flag, detected symptoms, profile-aware risk guidance and risk factors; saved to history with a profile snapshot |
| GET | `/analyses?limit=&offset=` | Bearer | Paginated history (`limit` 1–100, default 50) with `total` |
| DELETE | `/analyses/{id}` | Bearer | Delete one of your own analyses (204; 404 if not yours) |
| POST | `/agent/extract` | Bearer | Agent: structured extraction + follow-up questions (503 if Ollama is unavailable) |
| POST | `/agent/follow-up` | Bearer | Agent: re-runs extraction with the user's answers (`{symptoms, answers: [{question, answer}]}`, 1–5 answers) |

Example `/predict` response:

```json
{
  "analysis_id": 11,
  "created_at": "2026-12-15T16:26:02.851910",
  "input": "I have had a high fever, chills and joint pain for three days",
  "detected_symptoms": ["fever", "chills", "joint_pain"],
  "symptom_count": 3,
  "min_symptoms_for_classification": 3,
  "classification": "Chicken pox",
  "top_classifications": ["Chicken pox", "Malaria", "Bronchial Asthma"],
  "low_confidence": true,
  "insufficient_reason": null,
  "risk_level": "MEDIUM",
  "risk_message": "The detected symptoms may require medical attention, ...",
  "risk_factors": ["Age 65 or older increases the risk of complications from many illnesses."],
  "profile": {"age": 70, "sex": "female", "height_cm": 165, "weight_kg": 60, "bmi": 22.0, "bmi_category": "Normal weight"},
  "disclaimer": "This is an experimental dataset-based classification, not a medical diagnosis. ..."
}
```

### Minimum symptoms and "Insufficient information"

A model classification is only returned when the symptom extractor recognises at least **3 distinct symptoms** (`MIN_SYMPTOMS_FOR_CLASSIFICATION`, default 3). With 0–2 symptoms the API returns `"classification": "Insufficient information"`, an `insufficient_reason`, and no candidate classes, but **risk guidance is still given** (e.g. chest pain alone is still HIGH). Symptoms are counted with the project's dictionary (`symptom_dictionary.py`), so a symptom that is not in the dictionary does not count.

### Confidence

LinearSVC has no calibrated probabilities, so the API uses the top decision score. On the Stage 5 dataset only about 1.4% of samples have a negative top score, but free-text descriptions that differ from the training data usually do; these are returned with `"low_confidence": true` and the UI shows a warning. 
### How age, sex, height and weight are used

The Stage 5 classifier was trained on symptom text only; the dataset contains no age, sex, height or weight, so the **model itself cannot use them** (retraining would need a dataset that includes these fields). The profile is used by the rule-based risk layer instead, and each analysis stores a snapshot of the profile. The rules are simple prototype rules, not clinical guidelines:

| Profile condition | Effect |
|---|---|
| Age ≥ 65 | Note added; LOW → MEDIUM when any symptom is detected |
| Age < 5 | Note added; LOW → MEDIUM when any symptom is detected |
| Age < 1 with fever | HIGH |
| Adult BMI ≥ 30 | Obesity risk-factor note |
| Adult BMI < 18.5 | Underweight note; with weight loss → MEDIUM |
| Chest pain + male ≥ 40 or female ≥ 50 | Higher cardiovascular risk group note |

BMI = weight (kg) / height (m)². BMI categories are only shown for adults (18+), because adult cut-offs do not apply to children.

### Risk rules

- **HIGH (crisis message):** statements about suicide or self-harm.
- **HIGH:** breathing difficulty, chest pain, fainting, seizure, coughing/vomiting blood.
- **MEDIUM:** fever, vomiting, dizziness, blood in stool or urine, yellow skin, palpitations, difficulty swallowing, or any detected symptom described as "severe" / "şiddetli".
- **LOW:** everything else. The message states that this does not rule out a serious condition.
- The profile rules above can raise the level further.

## Model evaluation notes

The Stage 5 dataset contains 37,142 rows across 54 labels. On the recorded random stratified 80/20 split (`random_state=42`), the shipped pipeline gives (re-verified in December 2026):

- Accuracy: 0.9767
- Weighted F1: 0.9768

An exact-text overlap check found no identical texts shared between the training and test subsets. However, much of the data consists of templated symptom lists (e.g. "The patient reports: hip pain, elbow pain, …"), so these scores **overstate** performance on natural free-text descriptions. The model is trained on English text only; Turkish input is handled by the symptom extractor and risk rules, but the classification for Turkish text is not meaningful. These scores must not be presented as clinical accuracy.

## Security notes

- Passwords are hashed with bcrypt; passwords longer than bcrypt's 72-byte limit are rejected rather than silently truncated.
- Login returns the same message for unknown emails and wrong passwords, and verifies a dummy hash for unknown emails so response time does not reveal which emails are registered.
- Tokens are signed (itsdangerous) and expire after `TOKEN_MAX_AGE_SECONDS`. Logout is client-side (the token is discarded); there is no server-side revocation.
- All SQL uses parameterised queries; users can only read or delete their own analyses.
- Database outages return a clean 503 instead of a stack trace; security headers (`nosniff`, `X-Frame-Options: DENY`, `no-store`) are added to every response.
- CORS is restricted to `ALLOWED_ORIGINS`.
- The login rate limiter is in-memory, per process. Before any public deployment add HTTPS, a shared rate limiter (e.g. Redis), production database credentials, monitoring and backups, and do not store real patient data in this prototype.
