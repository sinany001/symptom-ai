import pytest

from symptom_extractor import extract_symptoms


@pytest.mark.parametrize(
    "text, expected",
    [
        ("I have a headache and fever.", {"headache", "fever"}),
        ("I have no fever but a bad cough", {"cough"}),
        ("No fever, but I have chest pain", {"chest_pain"}),
        ("I don't have a headache. I feel dizzy", {"dizziness"}),
        ("no chest pain or shortness of breath", set()),
        ("I HAVE A HEADACHE AND DIZZINESS", {"headache", "dizziness"}),
        ("Başım ağrıyor ama ateşim yok", {"headache"}),
        ("Nefes darlığım yok", set()),
        ("İshalim var", {"diarrhea"}),
        ("BAŞIM AĞRIYOR", {"headache"}),
        ("I passed out and coughed up blood", {"fainting", "coughing_blood"}),
        ("I want to kill myself", {"suicidal_thoughts"}),
        ("Dün bayıldım", {"fainting"}),
        ("asdfgh qwerty", set()),
    ],
)
def test_extract_symptoms(text, expected):
    assert set(extract_symptoms(text)) == expected


def test_no_duplicate_symptoms():
    result = extract_symptoms("I have a fever, high fever and I am feverish. Ateşim var.")
    assert result == ["fever"]
