# ========================================
# RISK ASSESSMENT
# ========================================
# Simple rule-based prototype. The symptom names below must match the
# keys produced by symptom_extractor / symptom_dictionary.

CRISIS_SYMPTOMS = {
    "suicidal_thoughts",
}

HIGH_RISK_SYMPTOMS = {
    "breathing_difficulty",
    "chest_pain",
    "fainting",
    "seizure",
    "coughing_blood",
}

MEDIUM_RISK_SYMPTOMS = {
    "fever",
    "vomiting",
    "dizziness",
    "blood_in_stool",
    "blood_in_urine",
    "yellow_skin",
    "palpitations",
    "difficulty_swallowing",
}

# Words that indicate the user describes a symptom as severe.
SEVERITY_WORDS = (
    "severe", "unbearable", "excruciating", "worst",
    "şiddetli", "dayanılmaz", "çok kötü",
)


def assess_risk(detected_symptoms, text=""):

    detected = set(detected_symptoms)
    lowered = str(text).lower()

    if detected.intersection(CRISIS_SYMPTOMS):

        return {
            "level": "HIGH",
            "message": (
                "Your message mentions thoughts of suicide or self-harm. "
                "You deserve support right now. Please contact local "
                "emergency services or a crisis line immediately (for "
                "example 112 in Türkiye or 988 in the US), or reach out to "
                "someone you trust."
            )
        }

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

    # Daha sonra orta riskli belirtileri kontrol et.
    # Kullanıcı bir belirtiyi "şiddetli" olarak tanımlarsa da orta risk.
    described_severe = detected and any(
        word in lowered for word in SEVERITY_WORDS
    )
    if detected.intersection(MEDIUM_RISK_SYMPTOMS) or described_severe:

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
