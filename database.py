"""PostgreSQL connection helpers and schema setup for SymptomAI."""
import os
from contextlib import contextmanager

import psycopg2


SCHEMA_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS users (
        id BIGSERIAL PRIMARY KEY,
        name VARCHAR(100) NOT NULL,
        email VARCHAR(320) NOT NULL UNIQUE,
        password_hash TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS analyses (
        id BIGSERIAL PRIMARY KEY,
        user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        symptoms TEXT NOT NULL,
        classification VARCHAR(255) NOT NULL,
        risk_level VARCHAR(20) NOT NULL,
        risk_message TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
    # Non-destructive upgrades for databases created by earlier versions
    # (email VARCHAR(150), classification VARCHAR(150)). Widening a VARCHAR
    # keeps all existing rows.
    "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(320)",
    "ALTER TABLE analyses ALTER COLUMN classification TYPE VARCHAR(255)",
    """
    CREATE INDEX IF NOT EXISTS idx_analyses_user_created
    ON analyses (user_id, created_at DESC)
    """,
    # Health profile used by the risk rules. Nullable so existing accounts
    # keep working; the API asks them to complete the profile.
    """
    ALTER TABLE users
        ADD COLUMN IF NOT EXISTS age SMALLINT CHECK (age BETWEEN 0 AND 120),
        ADD COLUMN IF NOT EXISTS sex VARCHAR(10)
            CHECK (sex IN ('female', 'male', 'other')),
        ADD COLUMN IF NOT EXISTS height_cm REAL
            CHECK (height_cm BETWEEN 40 AND 250),
        ADD COLUMN IF NOT EXISTS weight_kg REAL
            CHECK (weight_kg BETWEEN 2 AND 350)
    """,
    # Snapshot of the profile at the time of each analysis.
    """
    ALTER TABLE analyses
        ADD COLUMN IF NOT EXISTS age SMALLINT,
        ADD COLUMN IF NOT EXISTS sex VARCHAR(10),
        ADD COLUMN IF NOT EXISTS height_cm REAL,
        ADD COLUMN IF NOT EXISTS weight_kg REAL,
        ADD COLUMN IF NOT EXISTS bmi REAL
    """,
]


def connection_settings():
    return {
        "dbname": os.getenv("DB_NAME", "symptom_ai"),
        "user": os.getenv("DB_USER", "sinanyilmaz"),
        "password": os.getenv("DB_PASSWORD") or None,
        "host": os.getenv("DB_HOST", "localhost"),
        "port": os.getenv("DB_PORT", "5432"),
        "connect_timeout": 5,
    }


def get_connection():
    """Open a PostgreSQL connection using local environment settings."""
    return psycopg2.connect(**connection_settings())


@contextmanager
def db_connection():
    """Yield a connection; commit on success, roll back on error."""
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """Create tables and indexes if they do not exist (idempotent)."""
    with db_connection() as conn:
        with conn.cursor() as cursor:
            for statement in SCHEMA_STATEMENTS:
                cursor.execute(statement)


def database_available():
    try:
        with db_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute("SELECT 1")
        return True
    except psycopg2.Error:
        return False
