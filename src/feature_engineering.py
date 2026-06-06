"""
feature_engineering.py
----------------------
Creates higher-level features from preprocessed migraine data.

Outputs:
- engineered_features.csv (saved in data/processed/)
"""

from __future__ import annotations

import os
import pandas as pd

from src.config import (
    PROCESSED_DATA_DIR,
    MERGED_DATASET_PATH,
    TARGET_COLUMN,
)

ENGINEERED_DATASET_PATH = os.path.join(
    PROCESSED_DATA_DIR, "engineered_migraine_data.csv"
)


def load_data(path: str = MERGED_DATASET_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Merged dataset not found. Run merge_datasets.py first."
        )
    return pd.read_csv(path)


def create_lifestyle_score(df: pd.DataFrame) -> pd.Series:
    score = 0

    if "sleep_quality" in df.columns:
        sleep_map = {"poor": 1, "average": 2, "good": 3, "excellent": 4}
        sleep_num = (
            df["sleep_quality"]
            .astype(str)
            .str.lower()
            .map(sleep_map)
            .fillna(2)
        )
        score += (5 - sleep_num)

    if "screen_time_hours" in df.columns:
        score += pd.to_numeric(df["screen_time_hours"], errors="coerce").fillna(0)

    if "stress_level" in df.columns:
        score += pd.to_numeric(df["stress_level"], errors="coerce").fillna(0)

    return score


def create_environment_score(df: pd.DataFrame) -> pd.Series:
    score = 0

    if "airq" in df.columns:
        score += pd.to_numeric(df["airq"], errors="coerce").fillna(0)

    if "weather" in df.columns:
        weather_code = pd.factorize(df["weather"].astype(str))[0]
        score += weather_code

    return score


def create_migraine_risk_score(df: pd.DataFrame) -> pd.Series:
    score = 0

    if "severity" in df.columns:
        score += pd.to_numeric(df["severity"], errors="coerce").fillna(0) * 2

    if "frequency_per_month" in df.columns:
        score += pd.to_numeric(df["frequency_per_month"], errors="coerce").fillna(0)

    if "family_history" in df.columns:
        score += (
            df["family_history"]
            .astype(str)
            .str.lower()
            .isin(["yes", "true", "1"])
            .astype(int) * 2
        )

    return score



def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["lifestyle_score"] = create_lifestyle_score(df)
    df["environment_score"] = create_environment_score(df)
    df["migraine_risk_score"] = create_migraine_risk_score(df)

    return df


def main() -> None:
    df = load_data()
    df_eng = engineer_features(df)

    df_eng.to_csv(ENGINEERED_DATASET_PATH, index=False)

    print("✅ Feature engineering complete")
    print("Saved:", ENGINEERED_DATASET_PATH)
    print("New features added:",
          ["lifestyle_score", "environment_score", "migraine_risk_score"])


if __name__ == "__main__":
    main()
