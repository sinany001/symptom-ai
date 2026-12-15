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
