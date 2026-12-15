import pandas as pd
from sklearn.model_selection import train_test_split

data = pd.read_csv("data/expanded_dataset_stage5.csv")
data = data[["text", "label"]].dropna()
data["text"] = data["text"].astype(str).str.strip()
data["label"] = data["label"].astype(str).str.strip()
data = data.drop_duplicates(subset=["text", "label"])

X_train, X_test, y_train, y_test = train_test_split(
    data["text"],
    data["label"],
    test_size=0.2,
    random_state=42,
    stratify=data["label"],
)

train_texts = set(X_train.str.lower().str.strip())
test_texts = set(X_test.str.lower().str.strip())

overlap = train_texts.intersection(test_texts)

print("Eğitim metni:", len(train_texts))
print("Test metni:", len(test_texts))
print("İki tarafta da bulunan metin:", len(overlap))
print("Sızıntı oranı:", f"{len(overlap) / len(test_texts) * 100:.2f}%")
