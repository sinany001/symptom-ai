# ========================================
# RISK ASSESSMENT
# ========================================

HIGH_RISK_SYMPTOMS = {
    "breathing_difficulty",
    "chest_pain"
}

MEDIUM_RISK_SYMPTOMS = {
    "high fever",
    "fever",
    "severe itching",
    "vomiting",
    "dizziness"
}


def assess_risk(detected_symptoms):

    detected = set(detected_symptoms)

    # Öncelikle yüksek riskli belirtileri kontrol et
    if detected.intersection(HIGH_RISK_SYMPTOMS):

        return {
            "level": "HIGH",
            "message": (
                "A potentially serious symptom was detected by the prototype's "
                "basic rules. Seek urgent professional medical evaluation. "
                "If symptoms are severe, sudden, or worsening, contact local "
                "emergency services."
            )
        }

    # Daha sonra orta riskli belirtileri kontrol et
    if detected.intersection(MEDIUM_RISK_SYMPTOMS):

        return {
            "level": "MEDIUM",
            "message": (
                "The detected symptoms may require medical attention, "
                "especially if they persist or become more severe. "
                "Seek care sooner if you are concerned."
            )
        }

    # Diğer durumlar
    return {
        "level": "LOW",
        "message": (
            "This simple prototype did not identify one of its predefined "
            "high-risk symptoms. This does not rule out a serious condition "
            "or mean that you are safe. Seek professional medical advice if "
            "symptoms persist, worsen, or concern you."
        )
    }