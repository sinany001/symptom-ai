SYMPTOM_DICTIONARY = {
    "fever": ["fever", "high fever", "mild fever", "high temperature", "temperature", "feverish"],
    "cough": ["cough", "coughing", "persistent cough", "dry cough", "wet cough", "coughing up sputum"],
    "breathing_difficulty": ["difficulty breathing", "trouble breathing", "shortness of breath", "breathlessness", "difficulty in breathing"],
    "chest_pain": ["chest pain", "chest hurts", "chest aches", "sharp chest pain", "chest tightness"],
    "headache": ["headache", "headaches", "head pain", "frontal headache", "severe headache"],
    "dizziness": ["dizziness", "dizzy", "lightheaded", "light headed", "feeling faint"],
    "nausea": ["nausea", "nauseated", "nauseous", "feeling sick", "queasy"],
    "vomiting": ["vomiting", "vomit", "throwing up", "threw up"],
    "stomach_pain": ["stomach pain", "abdominal pain", "stomach ache", "stomachache", "belly pain", "lower abdominal pain", "upper abdominal pain", "sharp abdominal pain", "burning abdominal pain"],
    "back_pain": ["back pain", "lower back pain", "low back pain", "upper back pain"],
    "neck_pain": ["neck pain", "sore neck", "neck hurts", "stiff neck", "neck stiffness"],
    "sore_throat": ["sore throat", "throat pain", "painful throat"],
    "rash": ["rash", "skin rash", "red rash", "red spots on my skin", "skin eruption"],
    "itching": ["itching", "itchy", "severe itching", "intense itching", "itchy skin", "itchiness", "scratching"],
    "chills": ["chills", "shivering", "shivers"],
    "fatigue": ["fatigue", "tired", "exhausted", "worn out", "extreme tiredness", "feeling tired"],
    "weakness": ["weakness", "weak", "feeling weak", "lack of energy"],
    "muscle_pain": ["muscle pain", "muscle ache", "muscle aches", "muscle soreness", "sore muscles"],
    "joint_pain": ["joint pain", "joint aches", "painful joints", "swollen joints", "joint swelling"],
    "loss_of_appetite": ["loss of appetite", "lost appetite", "decreased appetite", "poor appetite", "reduced appetite"],
    "weight_loss": ["weight loss", "lost weight", "losing weight", "unintentional weight loss"],
    "blurred_vision": ["blurred vision", "blurry vision", "blurry eyesight"],
    "visual_disturbance": ["visual disturbance", "diminished vision", "spots or clouds in vision", "seeing spots"],
    "light_sensitivity": ["sensitivity to light", "sensitive to light", "light sensitivity", "photophobia", "bothered by light"],
    "acid_reflux": ["acid reflux", "heartburn", "acid regurgitation", "sour taste in my mouth", "regurgitation"],
    "indigestion": ["indigestion", "bloating", "stomach bloating", "feeling bloated", "belching", "excessive gas"],
    "yellow_skin": ["yellow skin", "skin turned yellow", "skin become yellow", "yellowing of the skin", "jaundice"],
    "dark_urine": ["dark urine", "urine is dark", "black urine"],
    "nasal_congestion": ["nasal congestion", "stuffy nose", "blocked nose", "sinus congestion", "runny nose", "coryza"],
    "ear_pain": ["ear pain", "earache", "pain in my ear"],
    "painful_urination": ["painful urination", "pain when urinating", "painful urination", "burning when urinating", "painful to urinate"],
    "frequent_urination": ["frequent urination", "urinating frequently", "peeing frequently", "need to urinate often"],
    "blood_in_urine": ["blood in urine", "bloody urine", "urine with blood"],
    "constipation": ["constipation", "constipated", "difficulty passing stool", "difficulty having a bowel movement"],
    "diarrhea": ["diarrhea", "loose stools", "watery stool", "watery stools"],
    "blood_in_stool": ["blood in stool", "bloody stool", "bloody stools", "rectal bleeding"],
    "difficulty_swallowing": ["difficulty swallowing", "difficulty in swallowing", "trouble swallowing", "painful swallowing"],
    "skin_dryness": ["dry skin", "skin dryness", "peeling skin", "scaly skin", "scaly patches"],
    "eye_redness": ["eye redness", "red eyes", "red eye"],
    "eye_discharge": ["eye discharge", "white discharge from eye", "discharge from the eye"],
    "palpitations": ["palpitations", "heart racing", "racing heartbeat", "increased heart rate"],
    "increased_thirst": ["increased thirst", "excessive thirst", "very thirsty", "thirsty all the time"],
    "frequent_hunger": ["increased hunger", "excessive hunger", "increased appetite"],
    "slow_healing": ["slow healing", "wounds heal slowly", "cuts heal slowly", "slow-healing wounds"],
    "numbness": ["numbness", "numb", "loss of sensation", "tingling", "pins and needles"],
    "swelling": ["swelling", "swollen", "swollen legs", "leg swelling", "lip swelling", "swollen eye"],
    # Red-flag symptoms used by the risk rules.
    "fainting": ["fainted", "fainting", "passed out", "lost consciousness", "loss of consciousness", "unconscious", "blacked out"],
    "seizure": ["seizure", "seizures", "convulsion", "convulsions", "fit of shaking"],
    "coughing_blood": ["coughing up blood", "coughed up blood", "cough up blood", "blood when i cough", "vomiting blood", "vomited blood", "throwing up blood"],
    "suicidal_thoughts": ["suicidal", "suicide", "kill myself", "end my life", "want to die", "hurt myself", "harm myself", "self-harm", "self harm"],
}


# Türkçe semptom ifadeleri
TURKISH_SYMPTOM_DICTIONARY = {
    "fever": [
        "ateşim var", "ateşim yükseldi", "yüksek ateşim var",
        "ateşliyim", "vücut sıcaklığım yüksek"
    ],
    "cough": [
        "öksürüyorum", "öksürüğüm var", "sürekli öksürüyorum",
        "kuru öksürüğüm var"
    ],
    "breathing_difficulty": [
        "nefes darlığım var", "nefes almakta zorlanıyorum",
        "nefesim daralıyor", "rahat nefes alamıyorum"
    ],
    "chest_pain": [
        "göğsüm ağrıyor", "göğüs ağrım var",
        "göğsümde ağrı var"
    ],
    "headache": [
        "başım ağrıyor", "baş ağrım var",
        "başım çok ağrıyor"
    ],
    "nausea": [
        "midem bulanıyor", "midem bulanmakta",
        "bulantım var", "mide bulantım var"
    ],
    "vomiting": [
        "kusuyorum", "kustum", "kusmam var"
    ],
    "stomach_pain": [
        "midem ağrıyor", "karın ağrım var",
        "karnım ağrıyor", "midemde ağrı var"
    ],
    "back_pain": [
        "sırtım ağrıyor", "belim ağrıyor",
        "bel ağrım var", "sırt ağrım var"
    ],
    "sore_throat": [
        "boğazım ağrıyor", "boğaz ağrım var",
        "boğazım acıyor"
    ],
    "dizziness": [
        "başım dönüyor", "baş dönmem var",
        "başım dönüyor gibi hissediyorum"
    ],
    "fatigue": [
        "yorgunum", "çok yorgunum", "kendimi yorgun hissediyorum",
        "halsizim", "halsizlik yaşıyorum"
    ],
    "weakness": [
        "kendimi güçsüz hissediyorum", "güçsüzüm",
        "gücüm yok"
    ],
    "itching": [
        "kaşınıyorum", "cildim kaşınıyor",
        "kaşıntım var"
    ],
    "rash": [
        "cildimde döküntü var", "döküntüm var",
        "cildimde kızarıklık var"
    ],
    "diarrhea": [
        "ishalim var", "ishal oldum", "ishalim"
    ],
    "constipation": [
        "kabızım", "kabızlık yaşıyorum",
        "kabızlık sorunum var"
    ],
    "nasal_congestion": [
        "burnum tıkalı", "burun tıkanıklığım var",
        "burnum tıkanıyor"
    ],
    "joint_pain": [
        "eklemlerim ağrıyor", "eklem ağrım var",
        "eklemlerimde ağrı var"
    ],
    "muscle_pain": [
        "kaslarım ağrıyor", "kas ağrım var",
        "vücudum ağrıyor"
    ],
    "chills": [
        "üşüyorum ve titriyorum", "titremem var",
        "titriyorum"
    ],
    "loss_of_appetite": [
        "iştahım yok", "iştahım azaldı",
        "canım yemek istemiyor"
    ],
    "painful_urination": [
        "idrar yaparken yanma var", "işerken yanıyor",
        "idrar yaparken ağrı hissediyorum"
    ],
    "frequent_urination": [
        "sık idrara çıkıyorum", "çok sık idrar yapıyorum"
    ],
    "yellow_skin": [
        "cildim sarardı", "sarılığım var",
        "gözlerim sarardı"
    ],
    "dark_urine": [
        "idrarım koyu renk", "koyu renk idrarım var"
    ],
    "acid_reflux": [
        "midem yanıyor", "mide yanmam var",
        "ağzıma acı su geliyor"
    ],
    "palpitations": [
        "kalbim çarpıyor", "kalp çarpıntım var",
        "kalbim hızlı atıyor"
    ],
    "increased_thirst": [
        "çok susuyorum", "aşırı susuyorum",
        "sürekli susuyorum"
    ],
    "weight_loss": [
        "kilo verdim", "kilo kaybettim",
        "istemeden kilo verdim"
    ],
    "blurred_vision": [
        "bulanık görüyorum", "görüşüm bulanık",
        "gözüm bulanık görüyor"
    ],
    "fainting": [
        "bayıldım", "bayılıyorum", "bilincimi kaybettim",
        "kendimden geçtim"
    ],
    "seizure": [
        "nöbet geçirdim", "havale geçirdim", "kasılma nöbeti"
    ],
    "coughing_blood": [
        "kan tükürüyorum", "öksürünce kan geliyor",
        "kan kustum", "kanlı balgam"
    ],
    "suicidal_thoughts": [
        "intihar", "kendimi öldürmek", "ölmek istiyorum",
        "kendime zarar vermek"
    ]
}
