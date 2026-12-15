import os
from pathlib import Path

import joblib
import psycopg2
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from passlib.context import CryptContext
from pydantic import BaseModel, EmailStr, Field, field_validator
from psycopg2.extras import RealDictCursor

from ai_agent import extract_symptom_information
from risk_assessment import assess_risk
from symptom_extractor import extract_symptoms


# Load local settings from .env. Environment variables override .env values.
load_dotenv()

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
serializer = URLSafeTimedSerializer(SECRET_KEY)

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
security = HTTPBearer(auto_error=True)

app = FastAPI(
    title="SymptomAI API",
    description=(
        "Educational symptom-information and preliminary classification API. "
        "It does not provide medical diagnoses."
    ),
    version="2.0.0",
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
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


class RegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: EmailStr
    password: str = Field(min_length=8, max_length=72)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Name cannot be empty.")
        return value


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=72)


class SymptomRequest(BaseModel):
    symptoms: str = Field(min_length=3, max_length=5000)

    @field_validator("symptoms")
    @classmethod
    def validate_symptoms(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3:
            raise ValueError("Please provide a longer symptom description.")
        return value


def get_connection():
    """Open a PostgreSQL connection using local environment settings."""
    return psycopg2.connect(
        dbname=os.getenv("DB_NAME", "symptom_ai"),
        user=os.getenv("DB_USER", "sinanyilmaz"),
        password=os.getenv("DB_PASSWORD") or None,
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", "5432"),
        connect_timeout=5,
    )


def get_current_user(token: str):
    try:
        payload = serializer.loads(token, max_age=60 * 60 * 24)
        user_id = payload.get("user_id")
        if not user_id:
            raise HTTPException(status_code=401, detail="Invalid token.")
    except (BadSignature, SignatureExpired):
        raise HTTPException(
            status_code=401,
            detail="Session expired or invalid. Please log in again.",
        )

    conn = get_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                "SELECT id, name, email FROM users WHERE id = %s",
                (user_id,),
            )
            user = cursor.fetchone()

        if not user:
            raise HTTPException(status_code=401, detail="User not found.")
        return dict(user)
    finally:
        conn.close()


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
    }


@app.post("/register")
def register(request: RegisterRequest):
    password_hash = pwd_context.hash(request.password)
    conn = get_connection()
    try:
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
        conn.commit()
        return {
            "message": "User registered successfully.",
            "user": {"id": user[0], "name": user[1], "email": user[2]},
        }
    except psycopg2.errors.UniqueViolation:
        conn.rollback()
        raise HTTPException(
            status_code=409,
            detail="This email is already registered.",
        )
    finally:
        conn.close()


@app.post("/login")
def login(request: LoginRequest):
    conn = get_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                """
                SELECT id, name, email, password_hash
                FROM users
                WHERE email = %s
                """,
                (str(request.email).lower(),),
            )
            user = cursor.fetchone()

        if not user or not pwd_context.verify(
            request.password, user["password_hash"]
        ):
            raise HTTPException(
                status_code=401,
                detail="Incorrect email or password.",
            )

        token = serializer.dumps({"user_id": user["id"]})
        return {
            "message": "Login successful.",
            "access_token": token,
            "token_type": "bearer",
            "user": {
                "id": user["id"],
                "name": user["name"],
                "email": user["email"],
            },
        }
    finally:
        conn.close()


@app.get("/me")
def me(
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    return get_current_user(credentials.credentials)


@app.post("/predict")
def predict(
    request: SymptomRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    user = get_current_user(credentials.credentials)
    user_input = request.symptoms

    detected_symptoms = extract_symptoms(user_input)

    # The Stage 5 pipeline performs TF-IDF transformation and classification.
    prediction = str(pipeline.predict([user_input])[0])

    risk_result = assess_risk(detected_symptoms)

    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO analyses (
                    user_id, symptoms, classification, risk_level, risk_message
                )
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    user["id"],
                    user_input,
                    prediction,
                    risk_result["level"],
                    risk_result["message"],
                ),
            )
            analysis_id = cursor.fetchone()[0]
        conn.commit()
    finally:
        conn.close()

    return {
        "analysis_id": analysis_id,
        "input": user_input,
        "detected_symptoms": detected_symptoms,
        "classification": prediction,
        "risk_level": risk_result["level"],
        "risk_message": risk_result["message"],
        "disclaimer": (
            "This is an experimental dataset-based classification, not a "
            "medical diagnosis. The model has not been clinically validated."
        ),
    }


@app.get("/analyses")
def analysis_history(
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    user = get_current_user(credentials.credentials)
    conn = get_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                """
                SELECT id, symptoms, classification, risk_level,
                       risk_message, created_at
                FROM analyses
                WHERE user_id = %s
                ORDER BY id DESC
                """,
                (user["id"],),
            )
            rows = cursor.fetchall()
        return {"analyses": [dict(row) for row in rows]}
    finally:
        conn.close()


@app.post("/agent/extract")
def agent_extract(
    request: SymptomRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    get_current_user(credentials.credentials)
    try:
        result = extract_symptom_information(request.symptoms)
        return result.model_dump()
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except Exception:
        raise HTTPException(
            status_code=503,
            detail=(
                "The local AI agent is unavailable. Check that Ollama is "
                "running and the configured model is installed."
            ),
        )
