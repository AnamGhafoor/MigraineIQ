# src/explainability.py
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from src.config import DATA_PROCESSED_DIR, ML_MODELS_DIR


# ======================================================
# LOAD DATA & MODEL
# ======================================================

def load_data():
    X_train = np.load(DATA_PROCESSED_DIR / "X_train.npy", allow_pickle=True)
    y_train = np.load(DATA_PROCESSED_DIR / "y_train.npy", allow_pickle=True)
    feature_names = pd.read_csv(DATA_PROCESSED_DIR / "feature_names.csv")["feature"].tolist()
    return X_train, y_train, feature_names


def load_best_model():
    """
    We use RandomForest because it performed best among ML models
    and supports feature importance naturally.
    """
    model_path = ML_MODELS_DIR / "RandomForest.joblib"
    if not model_path.exists():
        raise FileNotFoundError("RandomForest model not found. Train ML models first.")
    return joblib.load(model_path)


# ======================================================
# FEATURE IMPORTANCE
# ======================================================

def plot_feature_importance(model, feature_names, top_k=15):
    importances = model.feature_importances_
    fi = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False).head(top_k)

    plt.figure(figsize=(8, 5))
    plt.barh(fi["feature"][::-1], fi["importance"][::-1])
    plt.title("Top Feature Importances (RandomForest)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(DATA_PROCESSED_DIR / "feature_importance.png")
    plt.close()

    fi.to_csv(DATA_PROCESSED_DIR / "feature_importance.csv", index=False)
    print("✅ Feature importance saved")


# ======================================================
# HUMAN-READABLE EXPLANATION
# ======================================================

def generate_human_explanation(feature_importance_df):
    """
    Convert top features into human-readable insights.
    """
    explanations = []

    for _, row in feature_importance_df.iterrows():
        f = row["feature"]
        if "sleep" in f:
            explanations.append("Sleep quality strongly influences migraine severity.")
        elif "stress" in f:
            explanations.append("Higher stress levels increase migraine risk.")
        elif "screen" in f:
            explanations.append("Excessive screen time contributes to migraine episodes.")
        elif "airq" in f:
            explanations.append("Poor air quality is linked with higher migraine occurrence.")
        elif "medication" in f:
            explanations.append("Medication usage patterns affect migraine severity.")
        elif "age" in f:
            explanations.append("Age-related factors influence migraine susceptibility.")
        elif "food" in f:
            explanations.append("Certain food triggers are associated with migraines.")

    explanations = list(dict.fromkeys(explanations))  # remove duplicates

    with open(DATA_PROCESSED_DIR / "human_explanations.txt", "w", encoding="utf-8") as f:
        for e in explanations:
            f.write(f"- {e}\n")

    print("✅ Human-readable explanations generated")


# ======================================================
# MAIN
# ======================================================

def main():
    X_train, y_train, feature_names = load_data()
    model = load_best_model()

    plot_feature_importance(model, feature_names)

    fi_df = pd.read_csv(DATA_PROCESSED_DIR / "feature_importance.csv")
    generate_human_explanation(fi_df)

    print("\n✅ Explainability pipeline complete")
    print(f"Files saved in: {DATA_PROCESSED_DIR}")


if __name__ == "__main__":
    main()
