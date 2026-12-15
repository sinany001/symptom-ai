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
    r"\bçekmiyorum\b",
    r"\bolmuyor\b",
    r"\byaşamadım\b",
]

# A negation does not carry across a clause boundary such as
# "no fever but a cough" or "başım ağrıyor ama ateşim yok".
CLAUSE_BREAK = (
    r"[,;.!?]|\b(?:but|however|although|though|yet|"
    r"ama|fakat|ancak|lakin)\b"
)

TRAILING_NEGATION = r"^\s*(?:yok|değil|bulunmuyor)\b"


def normalize_text(text, turkish=False):
    """Metni küçük harfe çevirir ve boşlukları düzenler.

    Python's lower() turns "İ" into "i" + combining dot, which breaks
    matching. Turkish text also needs "I" -> "ı", but English text must
    keep "I" -> "i", so each dictionary is matched against its own form.
    """
    text = str(text).replace("İ", "i")
    if turkish:
        text = text.replace("I", "ı")
    text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def is_negated(text, start, end):
    """Semptom ifadesinin aynı cümlecikte olumsuzlanıp olumsuzlanmadığını kontrol eder."""
    prefix = text[max(0, start - 65):start]
    prefix = re.split(CLAUSE_BREAK, prefix)[-1].strip()

    # Türkçe: 'nefes darlığım yok', 'ateşim yok'
    suffix = re.split(CLAUSE_BREAK, text[end:end + 35])[0]
    if re.search(TRAILING_NEGATION, suffix):
        return True

    for pattern in NEGATION_PATTERNS:
        if re.search(pattern + r"(?:\s+[\w']+){0,4}\s*$", prefix):
            return True

    return False


def extract_symptoms(text):
    """
    İngilizce ve Türkçe cümlelerden bilinen semptomları çıkarır.
    Olumsuz belirtileri ve tekrarlanan kategorileri mümkün olduğunca eler.
    """
    detected_symptoms = []

    sources = [
        (SYMPTOM_DICTIONARY, normalize_text(text)),
        (TURKISH_SYMPTOM_DICTIONARY, normalize_text(text, turkish=True)),
    ]

    for dictionary, normalized in sources:
        turkish = dictionary is TURKISH_SYMPTOM_DICTIONARY
        for symptom, phrases in dictionary.items():
            if symptom in detected_symptoms:
                continue

            for phrase in sorted(phrases, key=len, reverse=True):
                phrase = normalize_text(phrase, turkish=turkish)
                pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"

                for match in re.finditer(pattern, normalized):
                    if not is_negated(normalized, match.start(), match.end()):
                        detected_symptoms.append(symptom)
                        break

                if symptom in detected_symptoms:
                    break

    return list(dict.fromkeys(detected_symptoms))
