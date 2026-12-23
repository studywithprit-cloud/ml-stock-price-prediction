# Historical Price Regression

Explore how an LSTM can fit a sequence of historical closing prices.

**Python · TensorFlow · LSTM**

## How it works

The preprocessing code reads a time series and prepares scaled sequences. Training writes a Keras model that the prediction script can reload.

## Run locally

Supply a licensed CSV at `data/raw/stock_data.csv` with `Date` and `Close` columns. Use a Python environment compatible with TensorFlow.

```powershell
python -m pip install -r requirements.txt
python src/train.py
python src/predict.py
```

## What to check

Check that training produces `models/lstm_model.keras`. Compare predictions against a simple previous-close baseline on held-out dates.

## Scope and limitations

The dataset and saved model are excluded. This is a historical modeling exercise and provides no basis for trading decisions.
