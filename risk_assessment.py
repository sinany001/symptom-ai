# ========================================
# RISK ASSESSMENT
# ========================================
# Simple rule-based prototype. The symptom names below must match the
# keys produced by symptom_extractor / symptom_dictionary.
#
# The optional profile (age, sex, height_cm, weight_kg) is used here
# because the Stage 5 classifier was trained on text only and cannot use
# demographic information.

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

OLDER_ADULT_AGE = 65
YOUNG_CHILD_AGE = 5

RISK_MESSAGES = {
    "HIGH": (
        "A potentially serious symptom was detected by the prototype's "
        "basic rules. Seek urgent professional medical evaluation. "
        "If symptoms are severe, sudden, or worsening, contact local "
        "emergency services."
    ),
    "MEDIUM": (
        "The detected symptoms may require medical attention, "
        "especially if they persist or become more severe. "
        "Seek care sooner if you are concerned."
    ),
    "LOW": (
        "This simple prototype did not identify one of its predefined "
        "high-risk symptoms. This does not rule out a serious condition "
        "or mean that you are safe. Seek professional medical advice if "
        "symptoms persist, worsen, or concern you."
    ),
}

CRISIS_MESSAGE = (
    "Your message mentions thoughts of suicide or self-harm. "
    "You deserve support right now. Please contact local "
    "emergency services or a crisis line immediately (for "
    "example 112 in Türkiye or 988 in the US), or reach out to "
    "someone you trust."
)


def calculate_bmi(height_cm, weight_kg):
    """Body-mass index (kg/m²) rounded to one decimal, or None."""
    if not height_cm or not weight_kg:
        return None
    height_m = float(height_cm) / 100
    return round(float(weight_kg) / (height_m * height_m), 1)


def bmi_category(bmi):
    """WHO adult BMI categories. Not meaningful for children."""
    if bmi is None:
        return None
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Normal weight"
    if bmi < 30:
        return "Overweight"
    return "Obesity"


def profile_risk_factors(detected, profile):
    """Human-readable notes about how the profile affects risk."""
    profile = profile or {}
    age = profile.get("age")
    sex = profile.get("sex")
    adult = age is not None and age >= 18
    bmi = calculate_bmi(profile.get("height_cm"), profile.get("weight_kg"))
    factors = []

    if age is not None and age >= OLDER_ADULT_AGE:
        factors.append(
            "Age 65 or older increases the risk of complications from "
            "many illnesses."
        )
    if age is not None and age < YOUNG_CHILD_AGE:
        factors.append(
            "Young children can become seriously ill quickly; a "
            "paediatric assessment is recommended."
        )
    if age is not None and age < 1 and "fever" in detected:
        factors.append(
            "Fever in an infant under one year old needs prompt medical "
            "evaluation."
        )

    if adult and bmi is not None:
        if bmi >= 30:
            factors.append(
                f"BMI {bmi} is in the obesity range, a risk factor for "
                "heart, lung and metabolic conditions."
            )
        elif bmi < 18.5:
            factors.append(f"BMI {bmi} is in the underweight range.")
            if "weight_loss" in detected:
                factors.append(
                    "Weight loss while already underweight should be "
                    "checked by a doctor."
                )

    cardiac_age = (sex == "male" and age is not None and age >= 40) or (
        sex == "female" and age is not None and age >= 50
    )
    if "chest_pain" in detected and cardiac_age:
        factors.append(
            "Chest pain at your age and sex is in a higher "
            "cardiovascular risk group."
        )

    return factors


def assess_risk(detected_symptoms, text="", profile=None):

    detected = set(detected_symptoms)
    lowered = str(text).lower()
    profile = profile or {}
    age = profile.get("age")
    risk_factors = profile_risk_factors(detected, profile)

    if detected.intersection(CRISIS_SYMPTOMS):
        return {
            "level": "HIGH",
            "message": CRISIS_MESSAGE,
            "risk_factors": risk_factors,
        }

    # Öncelikle yüksek riskli belirtileri kontrol et.
    # Kullanıcı bir belirtiyi "şiddetli" olarak tanımlarsa da orta risk.
    described_severe = detected and any(
        word in lowered for word in SEVERITY_WORDS
    )
    if detected.intersection(HIGH_RISK_SYMPTOMS):
        level = "HIGH"
    elif detected.intersection(MEDIUM_RISK_SYMPTOMS) or described_severe:
        level = "MEDIUM"
    else:
        level = "LOW"

    # Profil bilgisine göre riski yükselt.
    if age is not None and age < 1 and "fever" in detected:
        level = "HIGH"
    vulnerable_age = age is not None and (
        age >= OLDER_ADULT_AGE or age < YOUNG_CHILD_AGE
    )
    underweight_loss = (
        "weight_loss" in detected
        and (calculate_bmi(profile.get("height_cm"), profile.get("weight_kg")) or 99) < 18.5
        and age is not None and age >= 18
    )
    if level == "LOW" and detected and (vulnerable_age or underweight_loss):
        level = "MEDIUM"

    return {
        "level": level,
        "message": RISK_MESSAGES[level],
        "risk_factors": risk_factors,
    }
