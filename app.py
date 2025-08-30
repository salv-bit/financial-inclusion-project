# app.py
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Financial Inclusion Predictor", page_icon="📊", layout="centered")

BASE = Path(__file__).resolve().parent
ARTIFACTS = BASE / "artifacts"
MODEL_PATH = ARTIFACTS / "model.joblib"
META_PATH  = ARTIFACTS / "feature_meta.json"

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return model, meta

model, meta = load_artifacts()
num_meta = meta.get("numeric", {})
cat_meta = meta.get("categorical", {})

st.title("📊 Financial Inclusion in Africa — Predictor")
st.write("Provide feature values to estimate the probability that a person has/uses a bank account.")

with st.form("form"):
    inputs = {}

    if num_meta:
        st.subheader("Numeric features")
        for col, stats in num_meta.items():
            mn, mx = float(stats["min"]), float(stats["max"])
            md = float(stats["median"])
            val = st.number_input(col, min_value=mn, max_value=mx, value=md)
            inputs[col] = val

    if cat_meta:
        st.subheader("Categorical features")
        for col, cats in cat_meta.items():
            options = ["Unknown"] + list(cats)
            choice = st.selectbox(col, options=options, index=0)
            inputs[col] = None if choice == "Unknown" else choice

    submitted = st.form_submit_button("Predict")

if submitted:
    row = pd.DataFrame([inputs])
    proba = float(model.predict_proba(row)[0, 1])
    label = int(proba >= 0.5)

    st.success(f"Predicted probability of having a bank account: **{proba:.3f}**")
    st.metric("Predicted class (0=No, 1=Yes)", label)
    with st.expander("See input row"):
        st.dataframe(row)
