# Completion and verification notes

> **Superseded:** see `AUTONOMOUS_TEST_REPORT.md` and `README.md` for the current state (December 2026 completion pass).

This package contains the SymptomAI project with the Stage 5 model integrated into the FastAPI prediction endpoint.

## Changes made in this review

- Switched the backend from the old standalone classifier + TF-IDF files to `models/symptom_pipeline_stage5.pkl`.
- Added a model health endpoint at `GET /health`.
- Moved the authentication secret, database connection settings, model path, Ollama model, and CORS origins to environment configuration.
- Added `.env.example`; no real `.env` or secret key is included.
- Added `db_init.py` to create the PostgreSQL tables and index.
- Updated the frontend to read `VITE_API_URL` and show a useful message when the API cannot be reached.
- Updated the safety wording so LOW does not imply that the user is safe.
- Added Stage 5 pipeline smoke tests and risk-assessment tests.
- Replaced the oversized environment-generated requirements list with a smaller direct-dependency list. The serialized model metadata identifies scikit-learn 1.3.0, so that exact version is pinned.
- Removed local virtual environments, Git metadata, Python caches, and macOS metadata from this delivery archive.

## Checks completed in the review environment

- Python source compilation: passed.
- Project test suite: 8 passed.
- Stage 5 pipeline loaded and produced a prediction in a smoke test.

The review environment had scikit-learn 1.8.0 while the model was serialized with 1.3.0, so it emitted compatibility warnings during the smoke test. The delivered requirements pin 1.3.0 to match the model. The review environment did not have `psycopg2`, PostgreSQL, Ollama, or installed frontend node modules; therefore database, Ollama, and browser end-to-end workflows still need to be verified on the user's Mac after dependencies and services are configured.

## Before running locally

1. Create `.env` from `.env.example`.
2. Generate and set a private `SECRET_KEY`.
3. Confirm the PostgreSQL database/user settings and run `python db_init.py`.
4. Install Python requirements and start FastAPI.
5. Install frontend packages and run Vite.
6. Test registration, login, Stage 5 prediction, and analysis history using non-sensitive sample inputs.

This is an educational software prototype, not a clinically validated medical system.
