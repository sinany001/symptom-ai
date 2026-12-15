import re

from symptom_dictionary import (
    SYMPTOM_DICTIONARY,
    TURKISH_SYMPTOM_DICTIONARY,
)


NEGATION_PATTERNS = [
    r"\bno\b",
    r"\bnot\b",
    r"\bwithout\b",
    r"\bdon't have\b",
    r"\bdo not have\b",
    r"\bdoesn't have\b",
    r"\bdoes not have\b",
    r"\bnever\b",
    r"\bdenies\b",
    r"\bdenied\b",
    r"\babsence of\b",
    r"\bfree of\b",
    r"\byok\b",
    r"\bdeğil\b",
    r"\bbulunmuyor\b",
    r"\bhissetmiyorum\b",
    r"\byaşamıyorum\b",
    r"\byaşamıyorum\b",
    r"\bçekmiyorum\b",
    r"\bolmuyor\b",
    r"\byaşamadım\b",
]


def normalize_text(text):
    """Metni küçük harfe çevirir ve boşlukları düzenler."""
    text = str(text).lower().replace("ı", "ı")
    return re.sub(r"\s+", " ", text).strip()


def is_negated(text, start):
    """Semptom ifadesinden hemen önce olumsuzluk olup olmadığını kontrol eder."""
    prefix = text[max(0, start - 65):start]
    prefix = re.split(r"[,;.!?]", prefix)[-1].strip()

    # Türkçe: 'nefes darlığım yok', 'ateşim yok'
    if re.search(r"\b(yok|değil|bulunmuyor)\s*$", text[start:start + 35]):
        return True

    for pattern in NEGATION_PATTERNS:
        if re.search(pattern + r"(?:\s+\w+){0,4}\s*$", prefix):
            return True

    return False


def extract_symptoms(text):
    """
    İngilizce ve Türkçe cümlelerden bilinen semptomları çıkarır.
    Olumsuz belirtileri ve tekrarlanan kategorileri mümkün olduğunca eler.
    """
    text = normalize_text(text)
    detected_symptoms = []

    dictionaries = [
        SYMPTOM_DICTIONARY,
        TURKISH_SYMPTOM_DICTIONARY,
    ]

    for dictionary in dictionaries:
        for symptom, phrases in dictionary.items():
            for phrase in sorted(phrases, key=len, reverse=True):
                phrase = normalize_text(phrase)
                pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"

                for match in re.finditer(pattern, text):
                    if not is_negated(text, match.start()):
                        detected_symptoms.append(symptom)
                        break

                if symptom in detected_symptoms:
                    break

    return list(dict.fromkeys(detected_symptoms))
