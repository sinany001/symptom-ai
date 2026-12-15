import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")

STAGE4_FILE = DATA_DIR / "expanded_dataset_stage4.csv"
CANDIDATE_FILE = DATA_DIR / "large_dataset_candidate.csv"
OUTPUT_FILE = DATA_DIR / "expanded_dataset_stage5.csv"

SELECTED_DISEASES = [
    "concussion",
    "labyrinthitis",
    "rheumatoid arthritis",
    "pulmonary embolism",
    "heart attack",
    "acute kidney injury",
    "hypoglycemia",
    "iron deficiency anemia",
    "obstructive sleep apnea (osa)",
    "sepsis",
    "angina",
    "hypertensive heart disease",
    "bursitis",
    "liver disease",
    "fibromyalgia",
]

def normalize_symptoms(value):
    parts = [
        part.strip().lower()
        for part in str(value).split(",")
        if part.strip()
    ]
    return ", ".join(sorted(set(parts)))

def main():
    print("Stage 5 oluşturma işlemi başlıyor...\n")

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"{OUTPUT_FILE} zaten mevcut. Üzerine yazılmayacak."
        )

    stage4 = pd.read_csv(STAGE4_FILE)
    candidates = pd.read_csv(CANDIDATE_FILE)

    if not {"label", "text"}.issubset(stage4.columns):
        raise ValueError("Stage 4 sütunları beklenen formatta değil.")

    if not {"Disease", "Symptoms"}.issubset(candidates.columns):
        raise ValueError("Aday veri setinin sütunları beklenen formatta değil.")

    # Stage 4 verisini koru.
    stage4 = stage4[["label", "text"]].copy()
    stage4 = stage4.dropna(subset=["label", "text"])

    # Seçilen 15 hastalığı filtrele.
    candidates["Disease"] = (
        candidates["Disease"].astype(str).str.strip().str.lower()
    )

    selected = candidates[
        candidates["Disease"].isin(SELECTED_DISEASES)
    ].copy()

    selected = selected.dropna(subset=["Symptoms"])
    selected["Symptoms"] = selected["Symptoms"].astype(str).str.strip()
    selected = selected[selected["Symptoms"] != ""]

    # Belirti kombinasyonlarını standartlaştır.
    selected["normalized"] = selected["Symptoms"].apply(
        normalize_symptoms
    )

    # Birden fazla hastalık etiketi taşıyan kombinasyonları çıkar.
    label_counts = selected.groupby("normalized")["Disease"].nunique()
    conflicting = set(label_counts[label_counts > 1].index)

    conflict_rows = selected[
        selected["normalized"].isin(conflicting)
    ]

    selected = selected[
        ~selected["normalized"].isin(conflicting)
    ].copy()

    # Aynı hastalık ve aynı belirti kombinasyonunun tekrarını kaldır.
    selected = selected.drop_duplicates(
        subset=["Disease", "normalized"]
    )

    # Stage 4 ile aynı sütun formatına dönüştür.
    new_data = pd.DataFrame({
        "label": selected["Disease"].str.title(),
        "text": "The patient reports: "
                + selected["Symptoms"].str.strip()
                + "."
    })

    # Birleştir.
    stage5 = pd.concat(
        [stage4, new_data],
        ignore_index=True
    )

    stage5 = stage5.dropna(subset=["label", "text"])
    stage5.to_csv(OUTPUT_FILE, index=False)

    # Sonuçları raporla.
    print("STAGE 5 BAŞARIYLA OLUŞTURULDU\n")
    print("Stage 4 örnek sayısı:", len(stage4))
    print("Seçilen adayların başlangıç örnek sayısı:",
          len(candidates[candidates["Disease"].isin(SELECTED_DISEASES)]))
    print("Çakışma nedeniyle çıkarılan örnek:", len(conflict_rows))
    print("Yeni veri setine eklenen örnek:", len(new_data))
    print("Stage 5 toplam örnek sayısı:", len(stage5))
    print("Stage 5 hastalık sayısı:", stage5["label"].nunique())

    print("\nYeni eklenen hastalıkların örnek sayıları:")
    print(new_data["label"].value_counts().to_string())

    print("\nDosya:", OUTPUT_FILE)
    print("Stage 4 dosyası değiştirilmedi.")

if __name__ == "__main__":
    main()
