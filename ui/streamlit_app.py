import os
import sys
import streamlit as st

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.predict import predict_from_dict

st.set_page_config(page_title="Migraine Intelligence System", layout="centered")

st.title("🧠 Migraine Intelligence System")
st.caption("Interactive prediction dashboard")

with st.form("migraine_form"):
    age = st.number_input("Age", 5, 100, 25)
    gender = st.selectbox("Gender", ["female", "male"])
    stress_level = st.slider("Stress Level (0–5)", 0, 5, 3)
    sleep_quality = st.selectbox("Sleep Quality", ["poor", "average", "good"])
    screen_time_hours = st.slider("Screen Time (hours)", 0.0, 16.0, 6.0)
    severity = st.slider("Pain Severity (0–5)", 0, 5, 2)
    frequency_per_month = st.slider("Frequency per Month", 0, 30, 3)
    family_history = st.selectbox("Family History", ["yes", "no"])

    submit = st.form_submit_button("Predict")

if submit:
    data = {
        "age": age,
        "gender": gender,
        "stress_level": stress_level,
        "sleep_quality": sleep_quality,
        "screen_time_hours": screen_time_hours,
        "severity": severity,
        "frequency_per_month": frequency_per_month,
        "family_history": family_history,
    }

    result = predict_from_dict(data)

    st.success(f"Prediction: {result['label']}")
    if result["probability"] is not None:
        st.info(f"Confidence: {result['probability']*100:.1f}%")
