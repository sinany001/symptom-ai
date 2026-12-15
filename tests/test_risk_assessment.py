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


def test_bmi_calculation_and_categories():
    from risk_assessment import bmi_category, calculate_bmi

    assert calculate_bmi(180, 81) == 25.0
    assert calculate_bmi(None, 80) is None
    assert bmi_category(17.0) == "Underweight"
    assert bmi_category(22.0) == "Normal weight"
    assert bmi_category(27.0) == "Overweight"
    assert bmi_category(31.0) == "Obesity"


def test_older_age_raises_low_to_medium():
    profile = {"age": 70, "sex": "female", "height_cm": 165, "weight_kg": 60}
    assert assess_risk(["rash"], "rash", profile)["level"] == "MEDIUM"
    assert assess_risk(["rash"], "rash", {**profile, "age": 30})["level"] == "LOW"


def test_young_child_raises_low_to_medium():
    profile = {"age": 3, "sex": "male", "height_cm": 95, "weight_kg": 14}
    assert assess_risk(["cough"], "cough", profile)["level"] == "MEDIUM"


def test_profile_without_symptoms_stays_low():
    profile = {"age": 80, "sex": "male", "height_cm": 170, "weight_kg": 70}
    assert assess_risk([], "", profile)["level"] == "LOW"


def test_cardiovascular_note_depends_on_age_and_sex():
    man = {"age": 45, "sex": "male", "height_cm": 180, "weight_kg": 80}
    woman = {"age": 45, "sex": "female", "height_cm": 165, "weight_kg": 60}
    man_result = assess_risk(["chest_pain"], "", man)
    woman_result = assess_risk(["chest_pain"], "", woman)
    assert man_result["level"] == woman_result["level"] == "HIGH"
    assert any("cardiovascular" in note for note in man_result["risk_factors"])
    assert not any("cardiovascular" in note for note in woman_result["risk_factors"])


def test_underweight_with_weight_loss_is_medium():
    profile = {"age": 30, "sex": "female", "height_cm": 170, "weight_kg": 48}
    result = assess_risk(["weight_loss"], "", profile)
    assert result["level"] == "MEDIUM"
    assert any("underweight" in note.lower() for note in result["risk_factors"])


def test_bmi_notes_are_not_given_for_children():
    child = {"age": 10, "sex": "male", "height_cm": 140, "weight_kg": 70}
    assert assess_risk(["cough"], "", child)["risk_factors"] == []
