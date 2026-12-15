"""Create the SymptomAI PostgreSQL tables.

Run after PostgreSQL is running and the target database exists:
    python db_init.py
"""
from dotenv import load_dotenv
import os
import psycopg2

load_dotenv()

conn = psycopg2.connect(
    dbname=os.getenv("DB_NAME", "symptom_ai"),
    user=os.getenv("DB_USER", "sinanyilmaz"),
    password=os.getenv("DB_PASSWORD") or None,
    host=os.getenv("DB_HOST", "localhost"),
    port=os.getenv("DB_PORT", "5432"),
    connect_timeout=5,
)

try:
    with conn.cursor() as cursor:
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id BIGSERIAL PRIMARY KEY,
                name VARCHAR(100) NOT NULL,
                email VARCHAR(320) NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cursor.execute(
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
            """
        )
        cursor.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_analyses_user_created
            ON analyses (user_id, created_at DESC)
            """
        )
    conn.commit()
    print("SymptomAI database tables are ready.")
finally:
    conn.close()
