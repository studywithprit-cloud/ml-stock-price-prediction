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

## Reproducible smoke test

Run python -m unittest -v from the project root. The integration test trains and reloads an LSTM on 100 invented daily values in a temporary folder. No quotes or credentials are needed. Training reports the previous-close error on the same holdout. Lower mean absolute error indicates smaller absolute differences on that sample only.

Keep the JSON scale file alongside the Keras model when adding rows. Duplicate dates and invalid rows are rejected.

In one local synthetic smoke test, holdout MAE was 0.9476 for the LSTM and 0.1073 for the previous close. The simpler baseline won on this example. Values may vary with TensorFlow versions. This test verifies the pipeline only.

## Compare runs

Training writes lstm_model.metrics.json beside the model. Compare lstm_mae and previous_close_mae on the same holdout_rows. This file contains aggregate errors only. Copy it before rerunning training to preserve results.
