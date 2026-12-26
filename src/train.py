"""Train a baseline next-step LSTM on chronological historical data."""

from pathlib import Path

import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error

from data_preprocessing import create_dataset, load_and_preprocess_data
from model import build_lstm_model

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "stock_data.csv"
MODEL_PATH = ROOT / "models" / "lstm_model.keras"
TIME_STEP = 60
TRAINING_FRACTION = 0.8


def main():
    np.random.seed(42)
    tf.random.set_seed(42)
    scaled_data, scaler = load_and_preprocess_data(DATA_PATH, TRAINING_FRACTION)
    X, y = create_dataset(scaled_data, TIME_STEP)
    if len(X) < 2:
        raise ValueError(f"At least {TIME_STEP + 2} valid price rows are required to train and evaluate.")

    split_row = int(len(scaled_data) * TRAINING_FRACTION)
    split_sample = split_row - TIME_STEP
    if split_sample <= 0 or split_sample >= len(X):
        raise ValueError("The chronological train/test split does not leave enough samples on both sides.")

    X = X.reshape(X.shape[0], X.shape[1], 1)
    X_train, X_test = X[:split_sample], X[split_sample:]
    y_train, y_test = y[:split_sample], y[split_sample:]

    model = build_lstm_model((X_train.shape[1], 1))
    model.fit(X_train, y_train, epochs=10, batch_size=32, shuffle=False, verbose=1)

    predicted_scaled = model.predict(X_test, verbose=0)
    predicted_prices = scaler.inverse_transform(predicted_scaled).ravel()
    actual_prices = scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
    print(f"Chronological holdout MAE: {mean_absolute_error(actual_prices, predicted_prices):.4f}")
    naive = scaler.inverse_transform(X_test[:, -1, :]).ravel()
    print(f"Previous-close MAE: {mean_absolute_error(actual_prices, naive):.4f}")
    report = {
        "holdout_rows": int(len(actual_prices)),
        "lstm_mae": float(mean_absolute_error(actual_prices, predicted_prices)),
        "previous_close_mae": float(mean_absolute_error(actual_prices, naive)),
    }
    print("This historical fit metric is not evidence of future investment performance.")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    MODEL_PATH.with_suffix(".json").write_text(json.dumps({
        "scale": float(scaler.scale_[0]), "offset": float(scaler.min_[0])
    }), encoding="utf8")
    MODEL_PATH.with_suffix(".metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
