# src/ml_models.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    AdaBoostClassifier,
    AdaBoostRegressor,
)
from sklearn.svm import SVC, SVR

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

import joblib

from src.config import DATA_PROCESSED_DIR, ML_MODELS_DIR, RANDOM_SEED


def _load_split():
    X_train = np.load(DATA_PROCESSED_DIR / "X_train.npy", allow_pickle=True)
    X_test = np.load(DATA_PROCESSED_DIR / "X_test.npy", allow_pickle=True)
    y_train = np.load(DATA_PROCESSED_DIR / "y_train.npy", allow_pickle=True)
    y_test = np.load(DATA_PROCESSED_DIR / "y_test.npy", allow_pickle=True)
    return X_train, X_test, y_train, y_test


def _is_classification(y: np.ndarray) -> bool:
    """
    Decide task type:
    - If y has small number of unique values relative to n, treat as classification.
    """
    y_series = pd.Series(y)
    nunique = y_series.nunique(dropna=True)
    n = len(y_series)
    # heuristic: <= 15 unique labels AND not too many unique compared to n
    return (nunique <= 15) and (nunique / max(n, 1) < 0.2)


def _eval_classification(y_true, y_pred) -> Dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def _eval_regression(y_true, y_pred) -> Dict[str, Any]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred, squared=False)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_models() -> Tuple[pd.DataFrame, bool]:
    X_train, X_test, y_train, y_test = _load_split()

    classification = _is_classification(y_train)
    task = "classification" if classification else "regression"
    print(f"🧠 Detected task type: {task}")

    ML_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if classification:
        models = {
            "LogisticRegression": LogisticRegression(max_iter=2000, random_state=RANDOM_SEED),
            "NaiveBayes": GaussianNB(),
            "KNN": KNeighborsClassifier(n_neighbors=7),
            "DecisionTree": DecisionTreeClassifier(random_state=RANDOM_SEED),
            "RandomForest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_SEED),
            "ExtraTrees": ExtraTreesClassifier(n_estimators=300, random_state=RANDOM_SEED),
            "SVM": SVC(kernel="rbf", probability=True, random_state=RANDOM_SEED),
            "AdaBoost": AdaBoostClassifier(random_state=RANDOM_SEED),
            "GradientBoosting": GradientBoostingClassifier(random_state=RANDOM_SEED),
        }
    else:
        models = {
            "Ridge": Ridge(random_state=RANDOM_SEED),
            "KNNRegressor": KNeighborsRegressor(n_neighbors=7),
            "DecisionTreeRegressor": DecisionTreeRegressor(random_state=RANDOM_SEED),
            "RandomForestRegressor": RandomForestRegressor(n_estimators=300, random_state=RANDOM_SEED),
            "ExtraTreesRegressor": ExtraTreesRegressor(n_estimators=300, random_state=RANDOM_SEED),
            "SVR": SVR(kernel="rbf"),
            "AdaBoostRegressor": AdaBoostRegressor(random_state=RANDOM_SEED),
            "GradientBoostingRegressor": GradientBoostingRegressor(random_state=RANDOM_SEED),
        }

    rows = []
    details = {}

    for name, model in models.items():
        print(f"Training: {name}")
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        if classification:
            metrics = _eval_classification(y_test, y_pred)
            score = metrics["f1"]
        else:
            metrics = _eval_regression(y_test, y_pred)
            score = metrics["r2"]

        rows.append({"model": name, "primary_score": score, **{k: v for k, v in metrics.items() if k != "confusion_matrix"}})
        details[name] = metrics

        # save model
        joblib.dump(model, ML_MODELS_DIR / f"{name}.joblib")

    results_df = pd.DataFrame(rows).sort_values("primary_score", ascending=False).reset_index(drop=True)

    # save results summary
    results_df.to_csv(DATA_PROCESSED_DIR / "ml_results.csv", index=False)
    with open(DATA_PROCESSED_DIR / "ml_results_details.json", "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2)

    print("\n✅ ML training complete")
    print(results_df)

    return results_df, classification


if __name__ == "__main__":
    train_models()
