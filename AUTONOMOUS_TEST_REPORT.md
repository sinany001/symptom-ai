# SymptomAI – Autonomous Test Report

Date: 2026-12-15

## Completed checks

| Check | Result | Notes |
|---|---|---|
| Python compileall | PASS | All Python files compiled successfully. |
| Existing pytest suite | PASS | 8 passed. |
| Stage 5 model load and prediction | PASS | Pipeline loaded and returned a class prediction. |
| Stage 5 dataset integrity | PASS | 37,142 rows; 54 labels; 0 missing labels/texts; 0 duplicate (text, label) rows. |
| Backend `GET /` | PASS | TestClient returned HTTP 200. |
| Backend `GET /health` | PASS | Stage 5 pipeline reported loaded. |
| Backend `POST /predict` | PASS WITH MOCKS | Authenticated route returned a classification and risk guidance; database and current-user lookup were mocked. |
| Backend `GET /analyses` | PASS WITH MOCKS | Route returned HTTP 200; database was mocked. |
| Frontend dependency installation/build | BLOCKED | npm install could not complete because this environment could not resolve package registry DNS; Vite was therefore unavailable. |
| Real PostgreSQL integration | NOT RUN | This environment has no PostgreSQL server or psycopg2 driver installed. |
| Real browser end-to-end test | NOT RUN | Frontend dependencies could not be installed and no browser session to the user's Mac is available. |
| Ollama endpoint | NOT RUN | Requires a running Ollama service and downloaded model on the target machine. |

## Important compatibility note

The Stage 5 serialized model was created with scikit-learn 1.3.0. The available test environment has scikit-learn 1.8.0, so model loading emitted `InconsistentVersionWarning`. The prediction smoke test passed, but the model must be loaded using the pinned scikit-learn 1.3.0 environment on the target machine. `requirements.txt` pins this version, and the README has been corrected to match.

## Interpretation

The automated tests establish that the included Python tests pass and that the Stage 5 pipeline and API routes can execute in a mocked test environment. They do **not** establish successful connection to the user's PostgreSQL instance, frontend/browser integration, production readiness, or clinical validity. The reported model metrics are experimental dataset-split results, not clinical accuracy.

## Remaining target-machine checks

1. Install backend dependencies from `requirements.txt` in Python 3.11.
2. Configure a private `.env` and create the PostgreSQL database/tables.
3. Start FastAPI and verify `/health` and `/docs`.
4. Install frontend dependencies with `npm ci`, run the Vite build, and open the app in a browser.
5. Test registration, login, prediction persistence, and analysis history against the real database.
6. Test Ollama separately if the optional AI extraction feature is required.
