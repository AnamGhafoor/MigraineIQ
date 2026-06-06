# src/train_test_splitter.py
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from src.config import DATA_PROCESSED_DIR, RANDOM_SEED


def main() -> int:
    x_path = DATA_PROCESSED_DIR / "X.npy"
    y_path = DATA_PROCESSED_DIR / "y.npy"

    if not x_path.exists() or not y_path.exists():
        print("ERROR: X.npy or y.npy not found. Run preprocessing first.")
        return 1

    X = np.load(x_path, allow_pickle=True)
    y = np.load(y_path, allow_pickle=True)

    # If y is continuous, we'll treat this as regression later.
    # For now we just split cleanly.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_SEED,
        shuffle=True,
        stratify=None,  # set to y if classification with discrete labels
    )

    np.save(DATA_PROCESSED_DIR / "X_train.npy", X_train)
    np.save(DATA_PROCESSED_DIR / "X_test.npy", X_test)
    np.save(DATA_PROCESSED_DIR / "y_train.npy", y_train)
    np.save(DATA_PROCESSED_DIR / "y_test.npy", y_test)

    print("✅ Train/Test split complete")
    print("X_train:", X_train.shape, "X_test:", X_test.shape)
    print("y_train:", y_train.shape, "y_test:", y_test.shape)
    print(f"Saved to: {DATA_PROCESSED_DIR}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
