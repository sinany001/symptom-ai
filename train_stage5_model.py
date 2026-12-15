import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

DATA_PATH = "data/expanded_dataset_stage5.csv"
MODEL_PATH = "models/symptom_model_stage5.pkl"
PIPELINE_PATH = "models/symptom_pipeline_stage5.pkl"

# Mevcut modellerin üzerine yazılmasını engelle.
if os.path.exists(MODEL_PATH) or os.path.exists(PIPELINE_PATH):
    raise FileExistsError(
        "Stage 5 model dosyalarından biri zaten mevcut. "
        "Mevcut dosyalar korunacak."
    )

# 1. Veriyi yükle
data = pd.read_csv(DATA_PATH)
data = data[["text", "label"]].dropna()

data["text"] = data["text"].astype(str).str.strip()
data["label"] = data["label"].astype(str).str.strip()

data = data[
    (data["text"] != "") & (data["label"] != "")
]

data = data.drop_duplicates(
    subset=["text", "label"]
).reset_index(drop=True)

print("Toplam örnek:", len(data))
print("Hastalık sınıfı:", data["label"].nunique())

print("\nEn az örneğe sahip sınıflar:")
print(data["label"].value_counts().tail(10).to_string())

# 2. Eğitim ve test verisini ayır
X_train, X_test, y_train, y_test = train_test_split(
    data["text"],
    data["label"],
    test_size=0.2,
    random_state=42,
    stratify=data["label"],
)

print("\nEğitim örneği:", len(X_train))
print("Test örneği:", len(X_test))

# 3. TF-IDF ve SVM pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LinearSVC(random_state=42)),
])

# 4. Modeli eğit
print("\nStage 5 modeli eğitiliyor...")
pipeline.fit(X_train, y_train)

# 5. Test sonuçları
predictions = pipeline.predict(X_test)

print("\n--- Stage 5 Test Sonuçları ---")
print(f"Accuracy : {accuracy_score(y_test, predictions):.4f}")
print(
    f"Precision: {precision_score(y_test, predictions, average='weighted', zero_division=0):.4f}"
)
print(
    f"Recall   : {recall_score(y_test, predictions, average='weighted', zero_division=0):.4f}"
)
print(
    f"F1 Score : {f1_score(y_test, predictions, average='weighted', zero_division=0):.4f}"
)

print("\n--- Sınıf Bazlı Sonuçlar ---")
print(classification_report(y_test, predictions, zero_division=0))

# 6. Model dosyalarını kaydet
os.makedirs("models", exist_ok=True)

joblib.dump(pipeline.named_steps["classifier"], MODEL_PATH)
joblib.dump(pipeline, PIPELINE_PATH)

print("\nStage 5 modeli kaydedildi:")
print(MODEL_PATH)
print(PIPELINE_PATH)

print("\nÖnceki model dosyaları değiştirilmedi.")
