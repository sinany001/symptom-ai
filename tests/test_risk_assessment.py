from risk_assessment import assess_risk


def test_high_risk_symptom_is_flagged():
    result = assess_risk(["breathing_difficulty"])
    assert result["level"] == "HIGH"
    assert "urgent" in result["message"].lower()


def test_medium_risk_symptom_is_flagged():
    result = assess_risk(["fever"])
    assert result["level"] == "MEDIUM"


def test_low_risk_message_does_not_reassure_user():
    result = assess_risk(["rash"])
    assert result["level"] == "LOW"
    assert "does not rule out" in result["message"].lower()


def test_red_flag_symptoms_are_high_risk():
    for symptom in ["fainting", "seizure", "coughing_blood"]:
        assert assess_risk([symptom])["level"] == "HIGH"


def test_suicidal_thoughts_get_crisis_message():
    result = assess_risk(["suicidal_thoughts"])
    assert result["level"] == "HIGH"
    assert "crisis" in result["message"].lower()


def test_severity_words_raise_low_to_medium():
    assert assess_risk(["rash"], "I have a rash")["level"] == "LOW"
    assert assess_risk(["rash"], "I have a severe rash")["level"] == "MEDIUM"


def test_no_symptoms_is_low_even_with_severity_word():
    assert assess_risk([], "severe")["level"] == "LOW"


def test_all_risk_symptoms_exist_in_dictionary():
    from risk_assessment import (
        CRISIS_SYMPTOMS,
        HIGH_RISK_SYMPTOMS,
        MEDIUM_RISK_SYMPTOMS,
    )
    from symptom_dictionary import SYMPTOM_DICTIONARY

    for symptom in CRISIS_SYMPTOMS | HIGH_RISK_SYMPTOMS | MEDIUM_RISK_SYMPTOMS:
        assert symptom in SYMPTOM_DICTIONARY, symptom
