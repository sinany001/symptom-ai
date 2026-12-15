import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Tests always use a separate database so real data is never touched.
# These are set before main.py is imported; load_dotenv() does not
# override variables that already exist.
os.environ["DB_NAME"] = os.getenv("TEST_DB_NAME", "symptom_ai_test")
os.environ.setdefault("SECRET_KEY", "test-secret-key-" + "x" * 32)
os.environ["LOGIN_MAX_FAILURES"] = "5"
os.environ["MIN_SYMPTOMS_FOR_CLASSIFICATION"] = "3"

DEFAULT_PROFILE = {"age": 30, "sex": "female", "height_cm": 165, "weight_kg": 60}


def _ensure_test_database():
    import psycopg2
    from psycopg2 import sql

    from database import connection_settings

    settings = connection_settings()
    db_name = settings["dbname"]
    admin = psycopg2.connect(**{**settings, "dbname": "postgres"})
    admin.autocommit = True
    try:
        with admin.cursor() as cursor:
            cursor.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s", (db_name,)
            )
            if not cursor.fetchone():
                cursor.execute(
                    sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db_name))
                )
    finally:
        admin.close()


@pytest.fixture(scope="session")
def database():
    import psycopg2

    try:
        _ensure_test_database()
        from database import init_db

        init_db()
    except psycopg2.Error as error:
        pytest.skip(f"PostgreSQL is not available for integration tests: {error}")


@pytest.fixture
def client(database):
    from fastapi.testclient import TestClient

    import main
    from database import db_connection

    with db_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("TRUNCATE analyses, users RESTART IDENTITY CASCADE")
    main._login_failures.clear()

    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture
def register_and_login(client):
    def _create(
        email="alice@example.com",
        password="Password123",
        name="Alice",
        profile=DEFAULT_PROFILE,
    ):
        payload = {"name": name, "email": email, "password": password}
        if profile:
            payload.update(profile)
        response = client.post("/register", json=payload)
        assert response.status_code == 201, response.text
        response = client.post(
            "/login", json={"email": email, "password": password}
        )
        assert response.status_code == 200, response.text
        token = response.json()["access_token"]
        return {"Authorization": f"Bearer {token}"}

    return _create
