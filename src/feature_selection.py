"""
feature_selection.py
--------------------
1) Loads engineered dataset
2) Removes highly correlated numeric features
3) Trains a quick RandomForest for feature importance
4) Saves:
   - selected_migraine_data.csv
   - feature_importance.csv
   - pca_2d.csv
   - plots (corr_heatmap.png, feature_importance.png, pca_scatter.png)
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.config import PROCESSED_DATA_DIR, TARGET_COLUMN, RANDOM_STATE

ENGINEERED_DATASET_PATH = os.path.join(PROCESSED_DATA_DIR, "engineered_migraine_data.csv")

SELECTED_DATASET_PATH = os.path.join(PROCESSED_DATA_DIR, "selected_migraine_data.csv")
IMPORTANCE_CSV_PATH = os.path.join(PROCESSED_DATA_DIR, "feature_importance.csv")
PCA_CSV_PATH = os.path.join(PROCESSED_DATA_DIR, "pca_2d.csv")

PLOT_CORR_PATH = os.path.join(PROCESSED_DATA_DIR, "corr_heatmap.png")
PLOT_IMPORTANCE_PATH = os.path.join(PROCESSED_DATA_DIR, "feature_importance.png")
PLOT_PCA_PATH = os.path.join(PROCESSED_DATA_DIR, "pca_scatter.png")


def load_engineered(path: str = ENGINEERED_DATASET_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Engineered dataset not found at: {path}\n"
            f"Run: python -m src.feature_engineering"
        )
    return pd.read_csv(path)


def remove_high_correlation(df: pd.DataFrame, threshold: float = 0.90) -> pd.DataFrame:
    """
    Drops one feature from each pair of highly correlated numeric columns.
    """
    df = df.copy()
    if TARGET_COLUMN not in df.columns:
        return df

    X = df.drop(columns=[TARGET_COLUMN])
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    if len(numeric_cols) < 2:
        return df

    corr = X[numeric_cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))

    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    return df.drop(columns=to_drop, errors="ignore")


def plot_corr_heatmap(df: pd.DataFrame) -> None:
    """
    Saves correlation heatmap for numeric columns.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        return

    corr = numeric_df.corr()

    plt.figure(figsize=(12, 8))
    plt.imshow(corr, aspect="auto")
    plt.colorbar()
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=7)
    plt.yticks(range(len(corr.columns)), corr.columns, fontsize=7)
    plt.title("Correlation Heatmap (Numeric Features)")
    plt.tight_layout()
    plt.savefig(PLOT_CORR_PATH, dpi=200)
    plt.close()


def compute_feature_importance(df: pd.DataFrame) -> pd.DataFrame:
    """
    RandomForest importance on numeric-only columns (safe & fast).
    """
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found.")

    y = df[TARGET_COLUMN].astype(int)
    X = df.drop(columns=[TARGET_COLUMN])

    # Use numeric-only for stability
    X_num = X.select_dtypes(include=[np.number]).copy()
    if X_num.shape[1] == 0:
        raise ValueError("No numeric features available for importance.")

    # Fill NaNs
    X_num = X_num.fillna(X_num.median(numeric_only=True))

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    model.fit(X_num, y)

    imp = pd.DataFrame({
        "feature": X_num.columns,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    imp.to_csv(IMPORTANCE_CSV_PATH, index=False)

    # Plot top 20
    top = imp.head(20).iloc[::-1]
    plt.figure(figsize=(10, 7))
    plt.barh(top["feature"], top["importance"])
    plt.title("Top 20 Feature Importances (RandomForest)")
    plt.tight_layout()
    plt.savefig(PLOT_IMPORTANCE_PATH, dpi=200)
    plt.close()

    return imp


def run_pca_2d(df: pd.DataFrame) -> pd.DataFrame:
    """
    PCA 2D visualization on numeric features.
    Saves pca_2d.csv and a scatter plot.
    """
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found.")

    y = df[TARGET_COLUMN].astype(int)
    X = df.drop(columns=[TARGET_COLUMN])

    X_num = X.select_dtypes(include=[np.number]).copy()
    X_num = X_num.fillna(X_num.median(numeric_only=True))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_num)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    comps = pca.fit_transform(X_scaled)

    pca_df = pd.DataFrame(comps, columns=["PC1", "PC2"])
    pca_df[TARGET_COLUMN] = y.values
    pca_df.to_csv(PCA_CSV_PATH, index=False)

    plt.figure(figsize=(8, 6))
    plt.scatter(pca_df["PC1"], pca_df["PC2"], s=10)
    plt.title("PCA 2D (All Samples)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig(PLOT_PCA_PATH, dpi=200)
    plt.close()

    return pca_df


def main() -> None:
    df = load_engineered()

    # Save heatmap on original numeric columns
    plot_corr_heatmap(df)

    # Reduce correlated features
    df_selected = remove_high_correlation(df, threshold=0.90)

    # Save selected dataset
    df_selected.to_csv(SELECTED_DATASET_PATH, index=False)

    # Importance + PCA
    imp = compute_feature_importance(df_selected)
    _ = run_pca_2d(df_selected)

    print("✅ Feature selection complete")
    print("Saved selected dataset:", SELECTED_DATASET_PATH)
    print("Saved importance CSV:", IMPORTANCE_CSV_PATH)
    print("Saved PCA CSV:", PCA_CSV_PATH)
    print("Saved plots:")
    print(" -", PLOT_CORR_PATH)
    print(" -", PLOT_IMPORTANCE_PATH)
    print(" -", PLOT_PCA_PATH)
    print("Top 10 important features:")
    print(imp.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
