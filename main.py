import logging
import os
import re
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import psycopg2
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from passlib.context import CryptContext
from pydantic import BaseModel, EmailStr, Field, field_validator
from psycopg2.extras import RealDictCursor


# Load local settings from .env. Environment variables override .env values.
load_dotenv()

from ai_agent import extract_symptom_information  # noqa: E402
from database import database_available, db_connection, init_db  # noqa: E402
from risk_assessment import assess_risk  # noqa: E402
from symptom_extractor import extract_symptoms  # noqa: E402


logger = logging.getLogger("symptomai")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(
    os.getenv("MODEL_PIPELINE_PATH", "models/symptom_pipeline_stage5.pkl")
)
if not MODEL_PATH.is_absolute():
    MODEL_PATH = BASE_DIR / MODEL_PATH

if not MODEL_PATH.is_file():
    raise RuntimeError(
        f"Model pipeline not found: {MODEL_PATH}. "
        "Train Stage 5 or set MODEL_PIPELINE_PATH."
    )

# Stage 5 pipeline contains BOTH TF-IDF and LinearSVC.
# Do not load the old standalone vectorizer with the Stage 5 classifier.
pipeline = joblib.load(MODEL_PATH)

SECRET_KEY = os.getenv("SECRET_KEY", "").strip()
if len(SECRET_KEY) < 32 or SECRET_KEY.lower().startswith("replace"):
    raise RuntimeError(
        "SECRET_KEY is missing or too short. Create a .env file "
        "from .env.example and set a random key of at least 32 characters."
    )
serializer = URLSafeTimedSerializer(SECRET_KEY, salt="symptomai-auth")
TOKEN_MAX_AGE_SECONDS = int(os.getenv("TOKEN_MAX_AGE_SECONDS", 60 * 60 * 24))

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
# Verified when the email is unknown so login timing does not reveal
# which emails are registered.
DUMMY_PASSWORD_HASH = pwd_context.hash("symptomai-dummy-password")
security = HTTPBearer(auto_error=False)

# Login brute-force protection (in-memory, per process).
LOGIN_MAX_FAILURES = int(os.getenv("LOGIN_MAX_FAILURES", 5))
LOGIN_WINDOW_SECONDS = int(os.getenv("LOGIN_WINDOW_SECONDS", 15 * 60))
_login_failures = defaultdict(deque)
_login_lock = threading.Lock()

# On the Stage 5 dataset only ~1.4% of samples have a negative top SVM
# decision score; free-text inputs that differ from the training data
# usually do. A negative score is reported as low confidence.
LOW_CONFIDENCE_THRESHOLD = 0.0
INSUFFICIENT_INFORMATION = "Insufficient information"

DISCLAIMER = (
    "This is an experimental dataset-based classification, not a "
    "medical diagnosis. The model has not been clinically validated."
)


@asynccontextmanager
async def lifespan(app):
    # Create/upgrade tables at startup; the API still starts if the
    # database is down so /health can report the problem.
    try:
        init_db()
    except psycopg2.Error as error:
        logger.warning("Database initialisation skipped: %s", error)
    yield


app = FastAPI(
    title="SymptomAI API",
    description=(
        "Educational symptom-information and preliminary classification API. "
        "It does not provide medical diagnoses."
    ),
    version="2.1.0",
    lifespan=lifespan,
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(psycopg2.OperationalError)
async def database_unavailable_handler(request: Request, error):
    logger.error("Database unavailable: %s", error)
    return JSONResponse(
        status_code=503,
        content={
            "detail": "The database is unavailable. Please try again later."
        },
    )


@app.exception_handler(psycopg2.Error)
async def database_error_handler(request: Request, error):
    logger.exception("Database error", exc_info=error)
    return JSONResponse(
        status_code=500,
        content={"detail": "A database error occurred."},
    )


class RegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: EmailStr = Field(max_length=254)
    password: str = Field(min_length=8, max_length=72)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("Name cannot be empty.")
        if re.search(r"[<>]", value):
            raise ValueError("Name contains invalid characters.")
        return value

    @field_validator("password")
    @classmethod
    def validate_password(cls, value: str) -> str:
        # bcrypt only uses the first 72 bytes; reject longer passwords
        # instead of silently truncating them.
        if len(value.encode("utf-8")) > 72:
            raise ValueError("Password must be at most 72 bytes long.")
        if not re.search(r"[A-Za-z]", value) or not re.search(r"\d", value):
            raise ValueError(
                "Password must contain at least one letter and one number."
            )
        return value


class LoginRequest(BaseModel):
    email: EmailStr = Field(max_length=254)
    password: str = Field(min_length=1, max_length=72)


class SymptomRequest(BaseModel):
    symptoms: str = Field(min_length=3, max_length=5000)

    @field_validator("symptoms")
    @classmethod
    def validate_symptoms(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3:
            raise ValueError("Please provide a longer symptom description.")
        if not re.search(r"[^\W\d_]", value):
            raise ValueError("Please describe your symptoms in words.")
        return value


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
):
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=401,
            detail="Not authenticated.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = serializer.loads(
            credentials.credentials, max_age=TOKEN_MAX_AGE_SECONDS
        )
        user_id = payload.get("user_id") if isinstance(payload, dict) else None
    except (BadSignature, SignatureExpired):
        user_id = None

    if not user_id:
        raise HTTPException(
            status_code=401,
            detail="Session expired or invalid. Please log in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    with db_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                "SELECT id, name, email FROM users WHERE id = %s",
                (user_id,),
            )
            user = cursor.fetchone()

    if not user:
        raise HTTPException(
            status_code=401,
            detail="Session expired or invalid. Please log in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return dict(user)


def _client_key(request: Request, email: str) -> str:
    host = request.client.host if request.client else "unknown"
    return f"{host}|{email}"


def _recent_failures(key: str) -> deque:
    failures = _login_failures[key]
    cutoff = time.monotonic() - LOGIN_WINDOW_SECONDS
    while failures and failures[0] < cutoff:
        failures.popleft()
    return failures


def format_label(label: str) -> str:
    """Dataset labels mix casing ("acute bronchitis", "Common Cold")."""
    return label[:1].upper() + label[1:]


def classify(text: str, detected_symptoms: list[str]) -> dict:
    scores = pipeline.decision_function([text])[0]
    order = np.argsort(scores)[::-1][:3]
    top_score = float(scores[order[0]])
    low_confidence = top_score < LOW_CONFIDENCE_THRESHOLD

    candidates = [format_label(str(pipeline.classes_[i])) for i in order]

    # Without any recognised symptom and with a low score, the label is
    # effectively arbitrary (e.g. for "asdf qwerty"), so do not show one.
    if low_confidence and not detected_symptoms:
        return {
            "classification": INSUFFICIENT_INFORMATION,
            "top_classifications": [],
            "low_confidence": True,
        }

    return {
        "classification": candidates[0],
        "top_classifications": candidates,
        "low_confidence": low_confidence,
    }


@app.get("/")
def home():
    return {
        "message": "SymptomAI API is running.",
        "model": "Stage 5",
        "medical_notice": "Educational prototype; not a medical diagnosis.",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": pipeline is not None,
        "model_path": str(MODEL_PATH.name),
        "database": "ok" if database_available() else "unavailable",
    }


@app.post("/register", status_code=201)
def register(request: RegisterRequest):
    password_hash = pwd_context.hash(request.password)
    try:
        with db_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO users (name, email, password_hash)
                    VALUES (%s, %s, %s)
                    RETURNING id, name, email
                    """,
                    (
                        request.name,
                        str(request.email).lower(),
                        password_hash,
                    ),
                )
                user = cursor.fetchone()
    except psycopg2.errors.UniqueViolation:
        raise HTTPException(
            status_code=409,
            detail="This email is already registered.",
        )

    return {
        "message": "User registered successfully.",
        "user": {"id": user[0], "name": user[1], "email": user[2]},
    }


@app.post("/login")
def login(request: LoginRequest, http_request: Request):
    email = str(request.email).lower()
    key = _client_key(http_request, email)

    with _login_lock:
        if len(_recent_failures(key)) >= LOGIN_MAX_FAILURES:
            raise HTTPException(
                status_code=429,
                detail=(
                    "Too many failed login attempts. "
                    "Please wait a few minutes and try again."
                ),
            )

    with db_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                """
                SELECT id, name, email, password_hash
                FROM users
                WHERE email = %s
                """,
                (email,),
            )
            user = cursor.fetchone()

    password_hash = user["password_hash"] if user else DUMMY_PASSWORD_HASH
    password_ok = pwd_context.verify(request.password, password_hash)

    if not user or not password_ok:
        with _login_lock:
            _recent_failures(key).append(time.monotonic())
        raise HTTPException(
            status_code=401,
            detail="Incorrect email or password.",
        )

    with _login_lock:
        _login_failures.pop(key, None)

    token = serializer.dumps({"user_id": user["id"]})
    return {
        "message": "Login successful.",
        "access_token": token,
        "token_type": "bearer",
        "expires_in": TOKEN_MAX_AGE_SECONDS,
        "user": {
            "id": user["id"],
            "name": user["name"],
            "email": user["email"],
        },
    }


@app.get("/me")
def me(user: dict = Depends(get_current_user)):
    return user


@app.post("/predict")
def predict(
    request: SymptomRequest,
    user: dict = Depends(get_current_user),
):
    user_input = request.symptoms

    detected_symptoms = extract_symptoms(user_input)

    # The Stage 5 pipeline performs TF-IDF transformation and classification.
    result = classify(user_input, detected_symptoms)

    risk_result = assess_risk(detected_symptoms, user_input)

    with db_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO analyses (
                    user_id, symptoms, classification, risk_level, risk_message
                )
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id, created_at
                """,
                (
                    user["id"],
                    user_input,
                    result["classification"],
                    risk_result["level"],
                    risk_result["message"],
                ),
            )
            analysis_id, created_at = cursor.fetchone()

    return {
        "analysis_id": analysis_id,
        "created_at": created_at,
        "input": user_input,
        "detected_symptoms": detected_symptoms,
        **result,
        "risk_level": risk_result["level"],
        "risk_message": risk_result["message"],
        "disclaimer": DISCLAIMER,
    }


@app.get("/analyses")
def analysis_history(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    user: dict = Depends(get_current_user),
):
    with db_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                "SELECT COUNT(*) AS total FROM analyses WHERE user_id = %s",
                (user["id"],),
            )
            total = cursor.fetchone()["total"]
            cursor.execute(
                """
                SELECT id, symptoms, classification, risk_level,
                       risk_message, created_at
                FROM analyses
                WHERE user_id = %s
                ORDER BY created_at DESC, id DESC
                LIMIT %s OFFSET %s
                """,
                (user["id"], limit, offset),
            )
            rows = cursor.fetchall()

    return {
        "analyses": [dict(row) for row in rows],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@app.delete("/analyses/{analysis_id}", status_code=204)
def delete_analysis(
    analysis_id: int,
    user: dict = Depends(get_current_user),
):
    with db_connection() as conn:
        with conn.cursor() as cursor:
            # Scoped to the current user so nobody can delete another
            # user's records by guessing an id.
            cursor.execute(
                "DELETE FROM analyses WHERE id = %s AND user_id = %s",
                (analysis_id, user["id"]),
            )
            deleted = cursor.rowcount

    if not deleted:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return Response(status_code=204)


@app.post("/agent/extract")
def agent_extract(
    request: SymptomRequest,
    user: dict = Depends(get_current_user),
):
    try:
        result = extract_symptom_information(request.symptoms)
        return result.model_dump()
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except Exception:
        logger.exception("AI agent failed")
        raise HTTPException(
            status_code=503,
            detail=(
                "The local AI agent is unavailable. Check that Ollama is "
                "running and the configured model is installed."
            ),
        )
