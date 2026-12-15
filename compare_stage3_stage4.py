import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

stage3 = pd.read_csv("data/expanded_dataset_stage3.csv")[["text", "label"]].dropna()
stage4 = pd.read_csv("data/expanded_dataset_stage4.csv")[["text", "label"]].dropna()

for df in [stage3, stage4]:
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()

stage4 = stage4.drop_duplicates(subset=["text", "label"])
stage3 = stage3.drop_duplicates(subset=["text", "label"])

X_train4, X_test, y_train4, y_test = train_test_split(
    stage4["text"],
    stage4["label"],
    test_size=0.2,
    random_state=42,
    stratify=stage4["label"]
)

test_texts = set(X_test.str.lower().str.strip())

# Test metinlerini Stage 3 eğitim verisinden de çıkar.
train3 = stage3[
    ~stage3["text"].str.lower().str.strip().isin(test_texts)
]

def create_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LinearSVC(random_state=42))
    ])

model3 = create_pipeline()
model4 = create_pipeline()

print("Stage 3 eğitim örneği:", len(train3))
print("Stage 4 eğitim örneği:", len(X_train4))
print("Ortak test örneği:", len(X_test))

print("\nStage 3 modeli eğitiliyor...")
model3.fit(train3["text"], train3["label"])

print("Stage 4 modeli eğitiliyor...")
model4.fit(X_train4, y_train4)

pred3 = model3.predict(X_test)
pred4 = model4.predict(X_test)

print("\n--- AYNI TEST KÜMESİNDE KARŞILAŞTIRMA ---")

for name, predictions in [
    ("Stage 3", pred3),
    ("Stage 4", pred4)
]:
    print(f"\n{name}")
    print("Accuracy :", round(accuracy_score(y_test, predictions), 4))
    print("Precision:", round(precision_score(y_test, predictions, average="weighted", zero_division=0), 4))
    print("Recall   :", round(recall_score(y_test, predictions, average="weighted", zero_division=0), 4))
    print("F1 Score :", round(f1_score(y_test, predictions, average="weighted", zero_division=0), 4))
