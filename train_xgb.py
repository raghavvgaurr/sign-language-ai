import os
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import joblib

DATA_DIR = "sign_data"
SKIP_FILES = {"python gesture_ai_data.py.csv"}  # bad file in your dataset

print("Loading data...")
X, y = [], []

for file in os.listdir(DATA_DIR):
    if not file.endswith(".csv") or file in SKIP_FILES:
        continue
    label = file.replace(".csv", "")
    df = pd.read_csv(os.path.join(DATA_DIR, file), header=0)
    if df.shape[1] != 63:
        print(f"  Skipping {file} - wrong feature count ({df.shape[1]})")
        continue
    X.append(df.values)
    y += [label] * len(df)
    print(f"  Loaded '{label}': {len(df)} samples")

X = np.vstack(X)
y = np.array(y)
print(f"\nTotal: {len(y)} samples | Classes: {np.unique(y).tolist()}")

le = LabelEncoder()
y_enc = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")
print("\nTraining XGBoost...")

model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=-1,
    verbosity=0,
)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_test, y_test)],
    verbose=50,
)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("\n" + "=" * 50)
print(f"Test Accuracy: {acc:.4f} ({acc*100:.1f}%)")
print("=" * 50)
print("\nPer-class Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

model.save_model("sign_xgb_model.json")
joblib.dump(le, "sign_label_encoder.pkl")

print("Model saved: sign_xgb_model.json")
print("Encoder saved: sign_label_encoder.pkl")
print("\nDone! Run app.py next.")
