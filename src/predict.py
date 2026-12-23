"""Predict one next-step value from the most recent available price window."""

from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model

from data_preprocessing import load_and_preprocess_data

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "stock_data.csv"
MODEL_PATH = ROOT / "models" / "lstm_model.keras"
TIME_STEP = 60


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}. Run src/train.py first.")

    scaled_data, scaler = load_and_preprocess_data(DATA_PATH)
    if len(scaled_data) < TIME_STEP:
        raise ValueError(f"At least {TIME_STEP} valid price rows are required for a prediction.")

    model = load_model(MODEL_PATH)
    latest_window = scaled_data[-TIME_STEP:].reshape(1, TIME_STEP, 1)
    predicted_scaled = model.predict(latest_window, verbose=0)
    predicted_price = scaler.inverse_transform(predicted_scaled)[0, 0]
    print(f"Model next-step estimate: {predicted_price:.4f} (in the dataset's price units)")
    print("Experimental model output only. This is not financial advice or a trading signal.")


if __name__ == "__main__":
    main()
