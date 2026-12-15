"""Integration tests for the FastAPI backend against a real PostgreSQL test database."""
from unittest.mock import patch

import psycopg2

from ai_agent import SymptomInformation


# ---------- public endpoints ----------

def test_home_and_health(client):
    assert client.get("/").status_code == 200

    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["model_loaded"] is True
    assert body["database"] == "ok"


def test_security_headers_present(client):
    response = client.get("/")
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"


def test_cors_allows_frontend_origin(client):
    response = client.options(
        "/predict",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_cors_rejects_unknown_origin(client):
    response = client.options(
        "/predict",
        headers={
            "Origin": "http://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in response.headers


# ---------- registration ----------

def test_register_success_normalises_email(client):
    response = client.post(
        "/register",
        json={"name": "  Bob   Smith ", "email": "Bob@Example.COM", "password": "Password123"},
    )
    assert response.status_code == 201
    user = response.json()["user"]
    assert user["email"] == "bob@example.com"
    assert user["name"] == "Bob Smith"
    assert "password" not in str(response.json()).lower()


def test_password_is_stored_hashed(client):
    from database import db_connection

    client.post(
        "/register",
        json={"name": "Bob", "email": "bob@example.com", "password": "Password123"},
    )
    with db_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("SELECT password_hash FROM users")
            stored = cursor.fetchone()[0]
    assert stored != "Password123"
    assert stored.startswith("$2")


def test_register_duplicate_email_returns_409(client):
    payload = {"name": "Bob", "email": "bob@example.com", "password": "Password123"}
    assert client.post("/register", json=payload).status_code == 201
    payload["email"] = "BOB@example.com"
    response = client.post("/register", json=payload)
    assert response.status_code == 409


def test_register_validation_errors(client):
    bad_payloads = [
        {"name": "Bob", "email": "not-an-email", "password": "Password123"},
        {"name": "Bob", "email": "bob@example.com", "password": "short1"},
        {"name": "Bob", "email": "bob@example.com", "password": "onlyletters"},
        {"name": "Bob", "email": "bob@example.com", "password": "12345678"},
        {"name": "   ", "email": "bob@example.com", "password": "Password123"},
        {"name": "<script>", "email": "bob@example.com", "password": "Password123"},
        # 40 two-byte characters = 80 bytes, over bcrypt's 72-byte limit.
        {"name": "Bob", "email": "bob@example.com", "password": "ş" * 40 + "1"},
        {"email": "bob@example.com", "password": "Password123"},
    ]
    for payload in bad_payloads:
        response = client.post("/register", json=payload)
        assert response.status_code == 422, payload


# ---------- login ----------

def test_login_success_and_me(client, register_and_login):
    headers = register_and_login()
    response = client.get("/me", headers=headers)
    assert response.status_code == 200
    assert response.json()["email"] == "alice@example.com"


def test_login_is_case_insensitive_for_email(client, register_and_login):
    register_and_login()
    response = client.post(
        "/login", json={"email": "ALICE@example.com", "password": "Password123"}
    )
    assert response.status_code == 200


def test_login_wrong_password_and_unknown_email(client, register_and_login):
    register_and_login()
    wrong = client.post(
        "/login", json={"email": "alice@example.com", "password": "WrongPass1"}
    )
    unknown = client.post(
        "/login", json={"email": "nobody@example.com", "password": "Password123"}
    )
    assert wrong.status_code == 401
    assert unknown.status_code == 401
    # Same message so attackers cannot tell which emails exist.
    assert wrong.json()["detail"] == unknown.json()["detail"]


def test_login_rate_limited_after_repeated_failures(client, register_and_login):
    register_and_login()
    for _ in range(5):
        response = client.post(
            "/login", json={"email": "alice@example.com", "password": "WrongPass1"}
        )
        assert response.status_code == 401
    response = client.post(
        "/login", json={"email": "alice@example.com", "password": "Password123"}
    )
    assert response.status_code == 429


# ---------- authentication ----------

def test_protected_endpoints_require_token(client):
    assert client.get("/me").status_code == 401
    assert client.get("/analyses").status_code == 401
    assert client.post("/predict", json={"symptoms": "I have a cough"}).status_code == 401
    assert client.delete("/analyses/1").status_code == 401
    assert client.post("/agent/extract", json={"symptoms": "I have a cough"}).status_code == 401


def test_invalid_and_tampered_tokens_rejected(client, register_and_login):
    headers = register_and_login()
    token = headers["Authorization"].split()[1]
    for bad in ["garbage", token[:-2] + "xx"]:
        response = client.get("/me", headers={"Authorization": f"Bearer {bad}"})
        assert response.status_code == 401


def test_token_for_deleted_user_rejected(client, register_and_login):
    from database import db_connection

    headers = register_and_login()
    with db_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("DELETE FROM users")
    assert client.get("/me", headers=headers).status_code == 401


# ---------- prediction ----------

def test_predict_returns_classification_and_persists(client, register_and_login):
    headers = register_and_login()
    response = client.post(
        "/predict",
        json={"symptoms": "I have a skin rash, severe itching on my arms and dry skin"},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["symptom_count"] == 3
    assert body["insufficient_reason"] is None
    assert body["classification"]
    assert body["classification"] != "Insufficient information"
    assert len(body["top_classifications"]) == 3
    assert isinstance(body["low_confidence"], bool)
    assert "rash" in body["detected_symptoms"]
    assert body["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
    assert "not a medical diagnosis" in body["disclaimer"]

    history = client.get("/analyses", headers=headers).json()
    assert history["total"] == 1
    assert history["analyses"][0]["id"] == body["analysis_id"]


def test_predict_training_style_text_is_confident(client, register_and_login):
    headers = register_and_login()
    response = client.post(
        "/predict",
        json={"symptoms": "The patient reports: skin rash, itching, dry skin, scaly patches, joint pain."},
        headers=headers,
    )
    body = response.json()
    assert body["classification"] == "Psoriasis"
    assert body["low_confidence"] is False


def test_predict_high_risk_symptoms(client, register_and_login):
    headers = register_and_login()
    response = client.post(
        "/predict",
        json={"symptoms": "I have chest pain and shortness of breath"},
        headers=headers,
    )
    body = response.json()
    assert body["risk_level"] == "HIGH"
    assert {"chest_pain", "breathing_difficulty"} <= set(body["detected_symptoms"])
    # Two symptoms still get risk guidance, but no disease class.
    assert body["classification"] == "Insufficient information"


def test_predict_turkish_input(client, register_and_login):
    headers = register_and_login()
    response = client.post(
        "/predict",
        json={"symptoms": "Başım ağrıyor ve ateşim var ama öksürüğüm yok"},
        headers=headers,
    )
    body = response.json()
    assert response.status_code == 200
    assert set(body["detected_symptoms"]) == {"headache", "fever"}
    assert body["risk_level"] == "MEDIUM"


def test_predict_gibberish_is_not_classified(client, register_and_login):
    headers = register_and_login()
    response = client.post(
        "/predict", json={"symptoms": "asdfgh qwerty zxcv"}, headers=headers
    )
    body = response.json()
    assert response.status_code == 200
    assert body["classification"] == "Insufficient information"
    assert body["top_classifications"] == []
    assert body["low_confidence"] is True


def test_predict_validation(client, register_and_login):
    headers = register_and_login()
    for payload in [
        {"symptoms": ""},
        {"symptoms": "  a  "},
        {"symptoms": "12345 !!!"},
        {"symptoms": "x" * 5001},
        {},
    ]:
        response = client.post("/predict", json=payload, headers=headers)
        assert response.status_code == 422, payload


def test_predict_stores_sql_like_text_safely(client, register_and_login):
    headers = register_and_login()
    text = "headache'); DROP TABLE users; --"
    response = client.post("/predict", json={"symptoms": text}, headers=headers)
    assert response.status_code == 200
    history = client.get("/analyses", headers=headers).json()
    assert history["analyses"][0]["symptoms"] == text
    assert client.get("/me", headers=headers).status_code == 200


# ---------- history ----------

def test_history_pagination_and_order(client, register_and_login):
    headers = register_and_login()
    ids = []
    for text in ["I have a cough", "I have a headache", "I have a rash"]:
        ids.append(
            client.post("/predict", json={"symptoms": text}, headers=headers).json()["analysis_id"]
        )

    page = client.get("/analyses?limit=2", headers=headers).json()
    assert page["total"] == 3
    assert [a["id"] for a in page["analyses"]] == [ids[2], ids[1]]

    page = client.get("/analyses?limit=2&offset=2", headers=headers).json()
    assert [a["id"] for a in page["analyses"]] == [ids[0]]

    assert client.get("/analyses?limit=0", headers=headers).status_code == 422
    assert client.get("/analyses?limit=101", headers=headers).status_code == 422


def test_users_cannot_see_or_delete_each_others_analyses(client, register_and_login):
    alice = register_and_login()
    bob = register_and_login(email="bob@example.com", name="Bob")

    analysis_id = client.post(
        "/predict", json={"symptoms": "I have a cough"}, headers=alice
    ).json()["analysis_id"]

    assert client.get("/analyses", headers=bob).json()["total"] == 0
    assert client.delete(f"/analyses/{analysis_id}", headers=bob).status_code == 404
    assert client.get("/analyses", headers=alice).json()["total"] == 1


def test_delete_analysis(client, register_and_login):
    headers = register_and_login()
    analysis_id = client.post(
        "/predict", json={"symptoms": "I have a cough"}, headers=headers
    ).json()["analysis_id"]

    assert client.delete(f"/analyses/{analysis_id}", headers=headers).status_code == 204
    assert client.get("/analyses", headers=headers).json()["total"] == 0
    assert client.delete(f"/analyses/{analysis_id}", headers=headers).status_code == 404


# ---------- AI agent ----------

def test_agent_extract_success(client, register_and_login):
    headers = register_and_login()
    expected = SymptomInformation(
        symptoms=["cough"],
        duration="2 days",
        severity="mild",
        missing_information=[],
        follow_up_questions=[],
        uncertainty_notes=[],
    )
    with patch("main.extract_symptom_information", return_value=expected):
        response = client.post(
            "/agent/extract", json={"symptoms": "mild cough for 2 days"}, headers=headers
        )
    assert response.status_code == 200
    assert response.json()["duration"] == "2 days"


def test_agent_extract_unavailable_returns_503(client, register_and_login):
    headers = register_and_login()
    with patch(
        "main.extract_symptom_information",
        side_effect=ConnectionError("ollama down"),
    ):
        response = client.post(
            "/agent/extract", json={"symptoms": "mild cough for 2 days"}, headers=headers
        )
    assert response.status_code == 503


def test_agent_follow_up_success(client, register_and_login):
    headers = register_and_login()
    expected = SymptomInformation(
        symptoms=["cough"],
        duration="4 days",
        severity="mild",
        missing_information=[],
        follow_up_questions=[],
        uncertainty_notes=[],
    )
    with patch("main.answer_follow_up", return_value=expected) as mocked:
        response = client.post(
            "/agent/follow-up",
            json={
                "symptoms": "mild cough",
                "answers": [{"question": "How long?", "answer": " 4 days "}],
            },
            headers=headers,
        )
    assert response.status_code == 200
    assert response.json()["duration"] == "4 days"
    assert mocked.call_args.args[1][0].answer == "4 days"


def test_agent_follow_up_validates_answers(client, register_and_login):
    headers = register_and_login()
    for answers in [[], [{"question": "How long?", "answer": "   "}]]:
        response = client.post(
            "/agent/follow-up",
            json={"symptoms": "mild cough", "answers": answers},
            headers=headers,
        )
        assert response.status_code == 422
    assert client.post(
        "/agent/follow-up",
        json={"symptoms": "cough", "answers": [{"question": "Q", "answer": "A"}]},
    ).status_code == 401


# ---------- database failure ----------

def test_database_outage_returns_503(client):
    import database

    def broken_connection():
        raise psycopg2.OperationalError("connection refused")

    with patch.object(database, "get_connection", broken_connection):
        response = client.post(
            "/login", json={"email": "alice@example.com", "password": "Password123"}
        )
        health = client.get("/health")

    assert response.status_code == 503
    assert "database" in response.json()["detail"].lower()
    assert health.json()["database"] == "unavailable"


# ---------- minimum symptoms ----------

def test_one_or_two_symptoms_are_not_classified(client, register_and_login):
    headers = register_and_login()
    for text, count in [("I have a headache", 1), ("I have a headache and a fever", 2)]:
        body = client.post("/predict", json={"symptoms": text}, headers=headers).json()
        assert body["symptom_count"] == count
        assert body["classification"] == "Insufficient information"
        assert body["top_classifications"] == []
        assert "at least 3" in body["insufficient_reason"]
        assert body["risk_level"] in {"LOW", "MEDIUM", "HIGH"}


def test_three_symptoms_are_classified(client, register_and_login):
    headers = register_and_login()
    body = client.post(
        "/predict",
        json={"symptoms": "I have a headache, a fever and a cough"},
        headers=headers,
    ).json()
    assert body["symptom_count"] == 3
    assert body["classification"] != "Insufficient information"
    assert len(body["top_classifications"]) == 3


# ---------- health profile ----------

def test_register_returns_profile_with_bmi(client):
    response = client.post(
        "/register",
        json={
            "name": "Carol", "email": "carol@example.com", "password": "Password123",
            "age": 40, "sex": "male", "height_cm": 180, "weight_kg": 81,
        },
    )
    assert response.status_code == 201
    user = response.json()["user"]
    assert user["bmi"] == 25.0
    assert user["bmi_category"] == "Overweight"
    assert user["profile_complete"] is True


def test_register_profile_validation(client):
    base = {"name": "Carol", "email": "carol@example.com", "password": "Password123"}
    bad_profiles = [
        {"age": 30},  # partial profile
        {"age": -1, "sex": "male", "height_cm": 180, "weight_kg": 80},
        {"age": 121, "sex": "male", "height_cm": 180, "weight_kg": 80},
        {"age": 30, "sex": "x", "height_cm": 180, "weight_kg": 80},
        {"age": 30, "sex": "male", "height_cm": 1.8, "weight_kg": 80},  # metres
        {"age": 30, "sex": "male", "height_cm": 300, "weight_kg": 80},
        {"age": 30, "sex": "male", "height_cm": 45, "weight_kg": 300},  # BMI
    ]
    for profile in bad_profiles:
        response = client.post("/register", json={**base, **profile})
        assert response.status_code == 422, profile


def test_predict_requires_complete_profile(client, register_and_login):
    headers = register_and_login(profile=None)
    me = client.get("/me", headers=headers).json()
    assert me["profile_complete"] is False

    response = client.post(
        "/predict", json={"symptoms": "I have a headache"}, headers=headers
    )
    assert response.status_code == 400
    assert "profile" in response.json()["detail"].lower()


def test_update_profile(client, register_and_login):
    headers = register_and_login(profile=None)
    response = client.put(
        "/profile",
        json={"age": 70, "sex": "female", "height_cm": 160, "weight_kg": 80},
        headers=headers,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["profile_complete"] is True
    assert body["bmi"] == 31.2
    assert body["bmi_category"] == "Obesity"
    assert client.get("/me", headers=headers).json()["age"] == 70

    bad = client.put("/profile", json={"age": 70}, headers=headers)
    assert bad.status_code == 422
    assert client.put("/profile", json={}).status_code == 401


def test_profile_changes_risk_and_is_saved_with_analysis(client, register_and_login):
    young = register_and_login()
    older = register_and_login(
        email="old@example.com",
        profile={"age": 72, "sex": "male", "height_cm": 175, "weight_kg": 95},
    )
    text = "I have a rash and itching"

    young_body = client.post("/predict", json={"symptoms": text}, headers=young).json()
    older_body = client.post("/predict", json={"symptoms": text}, headers=older).json()

    assert young_body["risk_level"] == "LOW"
    assert older_body["risk_level"] == "MEDIUM"
    assert any("65" in note for note in older_body["risk_factors"])
    assert any("obesity" in note.lower() for note in older_body["risk_factors"])
    assert older_body["profile"]["bmi"] == 31.0

    saved = client.get("/analyses", headers=older).json()["analyses"][0]
    assert saved["age"] == 72
    assert saved["sex"] == "male"
    assert saved["bmi"] == 31.0


def test_infant_with_fever_is_high_risk(client, register_and_login):
    headers = register_and_login(
        profile={"age": 0, "sex": "female", "height_cm": 70, "weight_kg": 8}
    )
    body = client.post(
        "/predict", json={"symptoms": "My baby has a fever"}, headers=headers
    ).json()
    assert body["risk_level"] == "HIGH"
