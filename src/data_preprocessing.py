"""Load and scale chronological closing-price data without leaking future values."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def load_and_preprocess_data(filepath, training_fraction=0.8):
    df = pd.read_csv(filepath)
    missing = {"Date", "Close"} - set(df.columns)
    if missing:
        raise ValueError(f"Stock data is missing required columns: {', '.join(sorted(missing))}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True)
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    if df[["Date", "Close"]].isna().any().any() or df.Date.duplicated().any():
        raise ValueError("Dates must be unique and all rows must have a valid date and price.")
    df = df.sort_values("Date")
    values = df[["Close"]].to_numpy(dtype=np.float64)
    if len(values) < 3 or not np.isfinite(values).all():
        raise ValueError("Stock data must contain at least three finite closing prices.")
    if not 0 < training_fraction <= 1:
        raise ValueError("training_fraction must be greater than 0 and at most 1.")

    train_end = int(len(values) * training_fraction)
    if train_end < 2:
        raise ValueError("Not enough training rows to fit the price scaler.")

    # Learn the scale from training-period values only; future rows are transformed
    # with the same scale and therefore cannot leak into model preprocessing.
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(values[:train_end])
    return scaler.transform(values), scaler


def create_dataset(data, time_step=60):
    """Return every valid lookback window and its immediately following target."""
    if type(time_step) is not int or time_step <= 0:
        raise ValueError("time_step must be a positive integer.")
    values = np.asarray(data)
    if values.ndim != 2 or values.shape[1] != 1:
        raise ValueError("data must have shape (rows, 1).")
    if len(values) <= time_step:
        return np.empty((0, time_step), dtype=values.dtype), np.empty((0,), dtype=values.dtype)

    X, y = [], []
    for index in range(len(values) - time_step):
        X.append(values[index:index + time_step, 0])
        y.append(values[index + time_step, 0])
    return np.asarray(X), np.asarray(y)
