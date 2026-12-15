from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ai_agent import (
    FollowUpAnswer,
    SymptomInformation,
    answer_follow_up,
    apply_guardrails,
    extract_symptom_information,
    find_duration,
)


def model_output(**overrides):
    fields = dict(
        symptoms=[],
        duration="unknown",
        severity="unknown",
        missing_information=[],
        follow_up_questions=[],
        uncertainty_notes=[],
    )
    fields.update(overrides)
    return SymptomInformation(**fields)


def fake_client(info, calls=None):
    def chat(**kwargs):
        if calls is not None:
            calls.append(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content=info.model_dump_json()))

    return SimpleNamespace(chat=chat)


def test_extracts_structured_information():
    expected = SymptomInformation(
        symptoms=["cough", "fever"],
        duration="2 days",
        severity="moderate",
        missing_information=["Other associated symptoms"],
        follow_up_questions=["Do you have difficulty breathing?"],
        uncertainty_notes=[],
    )

    fake_response = SimpleNamespace(
    message=SimpleNamespace(
        content=expected.model_dump_json()
    )
)
    

    with patch("ai_agent.get_client", return_value=SimpleNamespace(chat=lambda **kw: fake_response)):
        result = extract_symptom_information(
            "I have a moderate cough and fever for 2 days."
        )

    assert result.symptoms == ["cough", "fever"]
    assert result.duration == "2 days"
    assert result.severity == "moderate"


def test_rejects_too_short_input():
    with pytest.raises(ValueError):
        extract_symptom_information("hi")


def test_handles_missing_parsed_result():
    from types import SimpleNamespace

    fake_response = SimpleNamespace(
        message=SimpleNamespace(content="")
    )

    with patch("ai_agent.get_client", return_value=SimpleNamespace(chat=lambda **kw: fake_response)):
        with pytest.raises(RuntimeError):
            extract_symptom_information("I have a cough.")
    

def test_invalid_model_output_is_runtime_error_not_value_error():
    fake_response = SimpleNamespace(
        message=SimpleNamespace(content='{"symptoms": "not-a-list"}')
    )

    with patch(
        "ai_agent.get_client",
        return_value=SimpleNamespace(chat=lambda **kw: fake_response),
    ):
        with pytest.raises(RuntimeError):
            extract_symptom_information("I have a cough.")


# ---------- guardrails ----------

def test_guardrails_remove_invented_and_negated_symptoms():
    info = model_output(symptoms=["headache", "fever", "rash"])
    checked, actions = apply_guardrails(info, "I have a headache but no fever.")
    assert checked.symptoms == ["headache"]
    assert any("do not have" in action for action in actions)
    assert any("not stated" in action for action in actions)


def test_guardrails_add_symptoms_the_model_missed():
    info = model_output(symptoms=["cough"])
    checked, _ = apply_guardrails(info, "I am coughing and feel nauseous.")
    assert "cough" in checked.symptoms
    assert "nausea" in checked.symptoms


def test_guardrails_fill_duration_and_drop_redundant_question():
    info = model_output(
        symptoms=["cough"],
        follow_up_questions=["How long have you had the cough?"],
        missing_information=["Duration of the cough"],
    )
    checked, _ = apply_guardrails(info, "I have had a cough for three days.")
    assert checked.duration == "3 days"
    assert not any("how long" in q.lower() for q in checked.follow_up_questions)
    assert not checked.missing_information or all(
        "duration" not in item.lower() for item in checked.missing_information
    )


def test_guardrails_reject_invented_duration_and_severity():
    info = model_output(symptoms=["headache"], duration="1 week", severity="severe")
    checked, _ = apply_guardrails(info, "I have a headache.")
    assert checked.duration == "unknown"
    assert checked.severity == "unknown"
    assert any("how long" in q.lower() for q in checked.follow_up_questions)
    assert any("severe" in q.lower() for q in checked.follow_up_questions)


def test_guardrails_remove_diagnosis_and_medication_advice():
    info = model_output(
        symptoms=["headache"],
        follow_up_questions=[
            "You might have a migraine.",
            "Try taking ibuprofen 400 mg.",
            "Are you taking any medication?",
        ],
    )
    checked, _ = apply_guardrails(info, "Terrible headache since yesterday.")
    assert checked.follow_up_questions == ["Are you taking any medication?"]
    assert checked.severity == "severe"


def test_guardrails_understand_turkish_input():
    info = model_output(symptoms=["headache", "fever"])
    checked, _ = apply_guardrails(info, "3 gündür başım ağrıyor ve hafif ateşim var")
    assert checked.symptoms == ["headache", "fever"]
    assert checked.duration == "3 days"
    assert checked.severity == "mild"


def test_find_duration_does_not_match_inside_words():
    assert find_duration("son gün kötüydü") is None
    assert find_duration("2 haftadır öksürüyorum") == "2 weeks"


# ---------- follow-up turn ----------

def test_follow_up_uses_answers_as_evidence():
    calls = []
    info = model_output(symptoms=["cough", "fever", "chest pain"])
    with patch("ai_agent.get_client", return_value=fake_client(info, calls)):
        result = answer_follow_up(
            "I have a cough and fever.",
            [
                FollowUpAnswer(question="How long have you had these symptoms?", answer="4 days"),
                FollowUpAnswer(question="Do you have chest pain?", answer="No"),
            ],
        )
    assert "Follow-up answers:" in calls[0]["messages"][1]["content"]
    assert result.duration == "4 days"
    assert "chest pain" not in result.symptoms


def test_follow_up_yes_answer_confirms_the_question():
    info = model_output(symptoms=["cough", "chest pain"])
    with patch("ai_agent.get_client", return_value=fake_client(info)):
        result = answer_follow_up(
            "I have a cough.",
            [FollowUpAnswer(question="Do you have chest pain?", answer="Yes, sometimes")],
        )
    assert result.symptoms == ["cough", "chest pain"]


def test_follow_up_requires_an_answer():
    with pytest.raises(ValueError):
        answer_follow_up("I have a cough.", [FollowUpAnswer(question="Q?", answer="  ")])


def test_guardrails_drop_notes_quoting_words_not_in_text():
    info = model_output(
        symptoms=["fever"],
        uncertainty_notes=[
            "Fever is described as 'high' (not specified).",
            "Cough is described as 'sometimes'.",
        ],
    )
    checked, _ = apply_guardrails(info, "I have a fever and cough sometimes.")
    assert checked.uncertainty_notes == ["Cough is described as 'sometimes'."]


def test_follow_up_does_not_repeat_answered_questions():
    question = "Do you have any other symptoms, such as fatigue?"
    info = model_output(
        symptoms=["cough"],
        follow_up_questions=[question + " No", "Do you smoke?"],
    )
    with patch("ai_agent.get_client", return_value=fake_client(info)):
        result = answer_follow_up(
            "I have a cough.", [FollowUpAnswer(question=question, answer="No")]
        )
    assert question + " No" not in result.follow_up_questions
    assert "Do you smoke?" in result.follow_up_questions


def test_guardrails_clean_symptom_list_items():
    info = model_output(symptoms=["Midem bulanity", "Ateş yok", "For 4 days"])
    checked, _ = apply_guardrails(info, "4 gündür midem bulanıyor, ateşim yok.")
    assert checked.symptoms == ["nausea"]
    assert checked.duration == "4 days"

