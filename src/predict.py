# src/predict.py
from __future__ import annotations

import numpy as np
import pandas as pd
import joblib

from src.config import DATA_PROCESSED_DIR, ML_MODELS_DIR


# ======================================================
# LOAD ARTIFACTS
# ======================================================

def load_artifacts():
    model = joblib.load(ML_MODELS_DIR / "RandomForest.joblib")

    feature_names = pd.read_csv(
        DATA_PROCESSED_DIR / "feature_names.csv"
    )["feature"].tolist()

    fi_df = pd.read_csv(DATA_PROCESSED_DIR / "feature_importance.csv")

    return model, feature_names, fi_df


MODEL, FEATURE_NAMES, FEATURE_IMPORTANCE = load_artifacts()


# ======================================================
# SAFE CONVERSION HELPERS
# ======================================================

def safe_int(value, default=0):
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except Exception:
        return default


def safe_float(value, default=0.0):
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


# ======================================================
# USER INPUT TO MODEL FEATURES
# ======================================================

def convert_user_input_to_model_features(user_input: dict) -> dict:
    row = {}

    # Numeric features
    row["age"] = safe_int(user_input.get("age"), 25)
    row["screen_time_hours"] = safe_float(user_input.get("screen_time_hours"), 0.0)
    row["airq"] = safe_int(user_input.get("airq"), 0)
    row["frequency_per_month"] = safe_int(user_input.get("frequency_per_month"), 0)
    row["duration_hours"] = safe_float(user_input.get("duration_hours"), 0.0)

    # Gender / Sex
    gender = str(user_input.get("gender", "")).lower().strip()

    row["gender_Female"] = 1 if gender == "female" else 0
    row["gender_Male"] = 1 if gender == "male" else 0
    row["sex_female"] = 1 if gender == "female" else 0
    row["sex_male"] = 1 if gender == "male" else 0

    # Sleep quality
    sleep = str(user_input.get("sleep_quality", "average")).lower().strip()

    row["sleep_quality_Poor"] = 1 if sleep == "poor" else 0
    row["sleep_quality_Average"] = 1 if sleep == "average" else 0
    row["sleep_quality_Good"] = 1 if sleep == "good" else 0

    # Stress level
    stress = safe_int(user_input.get("stress_level"), 5)

    row["stress_level_Low"] = 1 if stress <= 3 else 0
    row["stress_level_Medium"] = 1 if 4 <= stress <= 6 else 0
    row["stress_level_High"] = 1 if stress >= 7 else 0

    # Family history
    family = str(user_input.get("family_history", "no")).lower().strip()

    row["family_history_Yes"] = 1 if family == "yes" else 0
    row["family_history_No"] = 1 if family == "no" else 0

    # Main trigger
    trigger = str(user_input.get("trigger", "")).lower().strip()
    trigger = trigger.replace(" ", "_")

    trigger_map = {
        "stress": "trigger_Stress",
        "bright_light": "trigger_Bright_light",
        "dehydration": "trigger_Dehydration",
        "hormonal": "trigger_Hormonal",
        "lack_of_sleep": "trigger_Lack_of_sleep",
        "noise": "trigger_Noise",
        "weather_change": "trigger_Weather_change",
        "alcohol": "trigger_Alcohol",
    }

    for col in trigger_map.values():
        row[col] = 0

    if trigger in trigger_map:
        row[trigger_map[trigger]] = 1

    # Food trigger
    food = str(user_input.get("food_trigger", "")).lower().strip()
    food = food.replace(" ", "_")

    food_map = {
        "alcohol": "food_trigger_Alcohol",
        "caffeine": "food_trigger_Caffeine",
        "cheese": "food_trigger_Cheese",
        "chocolate": "food_trigger_Chocolate",
        "msg": "food_trigger_MSG",
    }

    for col in food_map.values():
        row[col] = 0

    if food in food_map:
        row[food_map[food]] = 1

    # Symptoms
    symptoms = str(user_input.get("symptoms", "")).lower()

    symptom_map = {
        "aura": "symptoms_Aura",
        "headache": "symptoms_Headache",
        "nausea": "symptoms_Nausea",
        "light": "symptoms_Sensitivity_to_light",
        "sensitivity": "symptoms_Sensitivity_to_light",
        "vomiting": "symptoms_Vomiting",
    }

    for col in symptom_map.values():
        row[col] = 0

    for key, col in symptom_map.items():
        if key in symptoms:
            row[col] = 1

    return row


# ======================================================
# FEATURE ALIGNMENT
# ======================================================

def align_features(user_df: pd.DataFrame) -> np.ndarray:
    X = pd.DataFrame(0.0, index=[0], columns=FEATURE_NAMES)

    for col in user_df.columns:
        if col in X.columns:
            X.loc[0, col] = float(user_df[col].iloc[0])

    return X.values


# ======================================================
# PREDICTION
# ======================================================

def predict_migraine(user_input: dict):
    converted_input = convert_user_input_to_model_features(user_input)

    user_df = pd.DataFrame([converted_input])
    X = align_features(user_df)

    pred = MODEL.predict(X)[0]

    confidence = None
    if hasattr(MODEL, "predict_proba"):
        probs = MODEL.predict_proba(X)[0]
        confidence = float(np.max(probs))

    explanation = generate_explanation(user_input)

    return {
        "prediction": pred,
        "confidence": confidence,
        "explanation": explanation,
    }


def predict_from_dict(user_input: dict):
    result = predict_migraine(user_input)

    return {
        "label": result["prediction"],
        "probability": result["confidence"],
        "explanation": result["explanation"],
    }


# ======================================================
# HUMAN EXPLANATION
# ======================================================

def generate_explanation(user_input: dict):
    reasons = []

    stress = safe_int(user_input.get("stress_level"), 0)
    screen_time = safe_float(user_input.get("screen_time_hours"), 0.0)
    airq = safe_int(user_input.get("airq"), 0)

    sleep = str(user_input.get("sleep_quality", "")).lower().strip()
    trigger = str(user_input.get("trigger", "")).replace("_", " ").title().strip()
    food = str(user_input.get("food_trigger", "")).replace("_", " ").title().strip()

    if sleep == "poor":
        reasons.append("Poor sleep quality may contribute to migraine risk.")

    if stress >= 7:
        reasons.append("High stress level was detected.")

    if screen_time >= 6:
        reasons.append("Screen time is high today.")

    # OpenWeather AQI is usually 1 to 5
    if airq >= 4:
        reasons.append("Poor air quality may be a possible environmental factor.")

    if trigger:
        reasons.append(f"Main trigger selected: {trigger}.")

    if food:
        reasons.append(f"Food trigger selected: {food}.")

    if not reasons:
        reasons.append("No major lifestyle or environmental trigger was detected.")

    return reasons


# ======================================================
# TEST
# ======================================================

if __name__ == "__main__":
    sample_input = {
        "age": 24,
        "gender": "female",
        "sleep_quality": "poor",
        "stress_level": 8,
        "screen_time_hours": 7,
        "airq": 4,
        "frequency_per_month": 5,
        "family_history": "yes",
        "trigger": "stress",
        "food_trigger": "chocolate",
        "symptoms": "headache nausea light",
        "duration_hours": 3,
    }

    print(predict_migraine(sample_input))