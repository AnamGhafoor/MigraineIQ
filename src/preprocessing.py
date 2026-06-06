# src/preprocessing.py
from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src.config import DATA_PROCESSED_DIR, MERGED_FILE


# ======================================================
# CONFIG
# ======================================================

TARGET_COLUMN = "severity"  # target variable
DROP_COLUMNS = ["id", "rownames", "time"]  # identifiers / non-learning columns


# ======================================================
# LOAD DATA
# ======================================================

def load_merged() -> pd.DataFrame:
    path = DATA_PROCESSED_DIR / MERGED_FILE
    if not path.exists():
        raise FileNotFoundError(f"Missing merged file: {path}")
    return pd.read_csv(path)


# ======================================================
# PREPROCESSOR
# ======================================================

def build_preprocessor(df: pd.DataFrame):
    """
    Build preprocessing pipeline:
    - Numeric: median imputation + standard scaling
    - Categorical: mode imputation + one-hot encoding
    """

    # Drop columns we never want to learn from
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])

    # Detect feature types
    numeric_features = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = df.select_dtypes(include=["object", "bool"]).columns.tolist()

    # Remove target from feature lists
    if TARGET_COLUMN in numeric_features:
        numeric_features.remove(TARGET_COLUMN)
    if TARGET_COLUMN in categorical_features:
        categorical_features.remove(TARGET_COLUMN)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,  # NEW sklearn-compatible
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

    return preprocessor, numeric_features, categorical_features


# ======================================================
# MAIN PIPELINE
# ======================================================

def preprocess_and_save():
    df = load_merged()

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found")

    # Separate features and target
    y = df[TARGET_COLUMN].values
    X = df.drop(columns=[TARGET_COLUMN])

    preprocessor, num_cols, cat_cols = build_preprocessor(df)

    print("Numeric features:", num_cols)
    print("Categorical features:", cat_cols)

    # Fit + transform
    X_processed = preprocessor.fit_transform(X)

    # Save arrays
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(DATA_PROCESSED_DIR / "X.npy", X_processed)
    np.save(DATA_PROCESSED_DIR / "y.npy", y)

    # Save feature names (CRUCIAL for explainability)
    cat_feature_names = (
        preprocessor.named_transformers_["cat"]
        .named_steps["encoder"]
        .get_feature_names_out(cat_cols)
    )
    feature_names = num_cols + list(cat_feature_names)

    pd.Series(feature_names, name="feature").to_csv(
        DATA_PROCESSED_DIR / "feature_names.csv", index=False
    )

    print("\n✅ Preprocessing complete")
    print(f"X shape: {X_processed.shape}")
    print(f"y shape: {y.shape}")
    print(f"Saved files in: {DATA_PROCESSED_DIR}")


# ======================================================
# ENTRY POINT
# ======================================================

if __name__ == "__main__":
    preprocess_and_save()