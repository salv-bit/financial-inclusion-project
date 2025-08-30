# train.py
import os, json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

# ---- paths
BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "data" / "Financial_inclusion_dataset.csv"   # <-- your file
ARTIFACTS = BASE / "artifacts"
ARTIFACTS.mkdir(exist_ok=True, parents=True)

# ---- load
df = pd.read_csv(DATA_PATH)

# normalise empty strings/“unknown”
def normalize_text(x):
    if isinstance(x, str):
        x = x.strip()
        if x == "" or x.lower() in {"unknown", "other", "others", "n/a", "na", "none"}:
            return np.nan
    return x

for c in df.columns:
    if df[c].dtype == object:
        df[c] = df[c].map(normalize_text)

# ---- target + IDs
TARGET = "bank_account"                  # Zindi column (Yes/No)
ID_COLS = [c for c in df.columns if c.lower() in {"uniqueid", "unique_id", "id"}]

# map Yes/No to 1/0
df[TARGET] = (
    df[TARGET]
    .astype(str).str.strip().str.lower()
    .map({"yes": 1, "no": 0, "y": 1, "n": 0, "1": 1, "0": 0})
)
df = df.dropna(subset=[TARGET])
df[TARGET] = df[TARGET].astype(int)

# drop duplicates
df = df.drop_duplicates()

# split X/y
X = df.drop(columns=[TARGET] + ID_COLS)
y = df[TARGET]

# detect column types
num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
cat_cols = [c for c in X.columns if c not in num_cols]

# mild outlier capping (IQR) on numeric columns
def cap_iqr(frame, cols):
    out = frame.copy()
    for col in cols:
        s = pd.to_numeric(out[col], errors="coerce")
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        out[col] = np.clip(s, lower, upper)
    return out

X[num_cols] = cap_iqr(X, num_cols)[num_cols]

# split
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# preprocessors
num_tf = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
cat_tf = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocess = ColumnTransformer([
    ("num", num_tf, num_cols),
    ("cat", cat_tf, cat_cols),
])

# classifier
clf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced_subsample"
)

pipe = Pipeline([
    ("prep", preprocess),
    ("clf", clf)
])

print("Training...")
pipe.fit(X_train, y_train)

# eval
proba = pipe.predict_proba(X_valid)[:, 1]
preds = (proba >= 0.5).astype(int)
acc = accuracy_score(y_valid, preds)
try:
    auc = roc_auc_score(y_valid, proba)
except Exception:
    auc = float("nan")

print(f"\nAccuracy: {acc:.4f} | ROC AUC: {auc:.4f}")
print("\nClassification report:\n", classification_report(y_valid, preds, digits=4))

# persist model
model_path = ARTIFACTS / "model.joblib"
joblib.dump(pipe, model_path, compress=3)
print(f"\nSaved model → {model_path}")

# export feature metadata for Streamlit inputs
meta = {"numeric": {}, "categorical": {}}
for c in num_cols:
    s = pd.to_numeric(X_train[c], errors="coerce")
    meta["numeric"][c] = {
        "min": float(np.nanpercentile(s, 1)),
        "max": float(np.nanpercentile(s, 99)),
        "median": float(np.nanmedian(s)),
    }
for c in cat_cols:
    top = (
        X_train[c].astype("object")
        .value_counts(dropna=True)
        .head(50).index.astype(str).tolist()
    )
    meta["categorical"][c] = sorted(set(top))

with open(ARTIFACTS / "feature_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print(f"Saved feature meta → {ARTIFACTS / 'feature_meta.json'}")

