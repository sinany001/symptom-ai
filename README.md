# SymptomAI

SymptomAI is an educational graduation-project prototype for symptom text classification and preliminary risk guidance. It combines a Stage 5 TF-IDF + LinearSVC pipeline, a FastAPI backend, PostgreSQL account/history storage, and a React/Vite frontend.

> **Medical safety notice:** SymptomAI is not a medical device and does not diagnose, rule out, or treat disease. The dataset and model have not been clinically validated. Predictions are experimental classifications only. A low risk label does not mean that a person is safe. Users with severe, sudden, or worsening symptoms should seek appropriate medical care.

## Project structure

```text
symptom-ai/
├── main.py
├── db_init.py
├── ai_agent.py
├── symptom_extractor.py
├── symptom_dictionary.py
├── risk_assessment.py
├── models/
│   └── symptom_pipeline_stage5.pkl
├── data/
│   └── expanded_dataset_stage5.csv
├── tests/
└── frontend/
```

## Requirements

- macOS, Linux, or Windows
- Python 3.11
- Node.js 20.19+ or 22.12+
- PostgreSQL
- Ollama is optional; it is only needed for `/agent/extract`

The serialized Stage 5 model was created with scikit-learn 1.3.0. The requirements file pins scikit-learn to 1.3.0; keep that version when loading the model.

## 1. Configure backend

From the project root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

Generate a random authentication secret:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Copy the generated value into `.env` as `SECRET_KEY=...`. Do not share or commit `.env`.

Check the database settings in `.env`. Defaults assume a local database named `symptom_ai` and PostgreSQL user `sinanyilmaz`. Change these values if your local PostgreSQL setup is different.

The database itself must already exist. If it does not, create it in PostgreSQL first:

```sql
CREATE DATABASE symptom_ai;
```

Create the application tables:

```bash
python db_init.py
```

## 2. Start the backend

From the project root, with the virtual environment activated:

```bash
uvicorn main:app --reload
```

- API: http://127.0.0.1:8000
- Health check: http://127.0.0.1:8000/health
- Interactive API docs: http://127.0.0.1:8000/docs

The backend loads `models/symptom_pipeline_stage5.pkl`. This pipeline includes both TF-IDF preprocessing and the trained LinearSVC classifier. It must be used as one pipeline; do not combine it with the old standalone TF-IDF vectorizer.

## 3. Start the frontend

Open a second terminal:

```bash
cd frontend
cp .env.example .env
npm install
npm run dev
```

Open the URL printed by Vite, normally http://localhost:5173.

The frontend reads `VITE_API_URL` from `frontend/.env`. The default points to the local FastAPI server.

## 4. Optional local AI extraction endpoint

The `/agent/extract` endpoint uses Ollama and the model configured by `OLLAMA_MODEL` in `.env` (default `llama3.2:1b`).

Install/start Ollama and pull the model:

```bash
ollama pull llama3.2:1b
ollama serve
```

If Ollama is not running, the core register/login/prediction/history workflow still works; only `/agent/extract` is unavailable.

## 5. Tests

From the project root:

```bash
python -m pytest -v
```

The tests do not replace end-to-end testing with a running PostgreSQL server and browser.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Model/API health |
| POST | `/register` | Create account |
| POST | `/login` | Sign in and receive bearer token |
| GET | `/me` | Current user |
| POST | `/predict` | Stage 5 classification and risk guidance |
| GET | `/analyses` | Authenticated analysis history |
| POST | `/agent/extract` | Optional Ollama structured symptom extraction |

## Model evaluation notes

The Stage 5 dataset contains 37,142 rows across 54 labels. The recorded random stratified 80/20 split produced:

- Accuracy: 0.9767
- Weighted precision: 0.9776
- Weighted recall: 0.9767
- Weighted F1: 0.9768

An exact-text overlap check found no identical text strings shared between that split's training and test subsets. This does not rule out semantically similar samples or template leakage. The dataset contains experimental source data and the model has not undergone clinical validation. These scores must not be presented as clinical accuracy or real-world diagnostic performance.

## Security and deployment notes

- Keep `.env` private.
- Use a unique, randomly generated `SECRET_KEY`.
- The included local CORS origins and PostgreSQL defaults are for development.
- Before public deployment, configure HTTPS, production database credentials, restrictive CORS, rate limiting, monitoring, backups, and a security review.
- Do not store real patient data in this graduation-project prototype.
