# src/dl_models.py
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

from src.config import DATA_PROCESSED_DIR, DL_MODELS_DIR, RANDOM_SEED


def load_split():
    X_train = np.load(DATA_PROCESSED_DIR / "X_train.npy", allow_pickle=True)
    X_test = np.load(DATA_PROCESSED_DIR / "X_test.npy", allow_pickle=True)
    y_train = np.load(DATA_PROCESSED_DIR / "y_train.npy", allow_pickle=True)
    y_test = np.load(DATA_PROCESSED_DIR / "y_test.npy", allow_pickle=True)
    return X_train, X_test, y_train, y_test


def is_classification(y: np.ndarray) -> bool:
    return len(np.unique(y)) <= 15


def build_ann(input_dim: int, output_dim: int, classification: bool):
    model = Sequential([
        Dense(64, activation="relu", input_shape=(input_dim,)),
        Dense(32, activation="relu"),
    ])
    if classification:
        model.add(Dense(output_dim, activation="softmax"))
        model.compile(optimizer=Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    else:
        model.add(Dense(1))
        model.compile(optimizer=Adam(1e-3), loss="mse", metrics=["mae"])
    return model


def build_deep_ann(input_dim: int, output_dim: int, classification: bool):
    model = Sequential([
        Dense(128, activation="relu", input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(0.30),

        Dense(64, activation="relu"),
        BatchNormalization(),
        Dropout(0.30),

        Dense(32, activation="relu"),
    ])
    if classification:
        model.add(Dense(output_dim, activation="softmax"))
        model.compile(optimizer=Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    else:
        model.add(Dense(1))
        model.compile(optimizer=Adam(1e-3), loss="mse", metrics=["mae"])
    return model


def train_and_save(model, X_train, y_train, X_test, y_test, name: str, classification: bool):
    DL_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=100,
        batch_size=32,
        callbacks=[es],
        verbose=1
    )

    model.save(DL_MODELS_DIR / f"{name}.keras")

    # Plot
    plt.figure(figsize=(8, 4))
    if classification:
        plt.plot(history.history["accuracy"], label="train_acc")
        plt.plot(history.history["val_accuracy"], label="val_acc")
        plt.ylabel("Accuracy")
    else:
        plt.plot(history.history["mae"], label="train_mae")
        plt.plot(history.history["val_mae"], label="val_mae")
        plt.ylabel("MAE")
    plt.xlabel("Epoch")
    plt.title(name)
    plt.legend()
    plt.tight_layout()
    plt.savefig(DL_MODELS_DIR / f"{name}_training.png")
    plt.close()

    # Quick evaluation (classification only)
    if classification:
        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        print(f"✅ {name} | val_acc={acc:.4f} | val_f1={f1:.4f}")

    return history


def main():
    np.random.seed(RANDOM_SEED)

    X_train, X_test, y_train, y_test = load_split()
    classification = is_classification(y_train)
    print("🧠 Task type:", "classification" if classification else "regression")

    if classification:
        le = LabelEncoder()
        y_train = le.fit_transform(y_train)
        y_test = le.transform(y_test)
        output_dim = len(np.unique(y_train))
    else:
        output_dim = 1

    input_dim = X_train.shape[1]

    print("\nTraining ANN...")
    ann = build_ann(input_dim, output_dim, classification)
    train_and_save(ann, X_train, y_train, X_test, y_test, "ANN", classification)

    print("\nTraining Deep ANN...")
    deep = build_deep_ann(input_dim, output_dim, classification)
    train_and_save(deep, X_train, y_train, X_test, y_test, "Deep_ANN", classification)

    print("\n✅ DL done. Saved in:", DL_MODELS_DIR)


if __name__ == "__main__":
    main()
