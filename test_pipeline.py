import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from data_preprocessing import load_and_preprocess_data, create_dataset


class Pipeline(unittest.TestCase):
    def test_windows(self):
        x, y = create_dataset(np.arange(5).reshape(-1, 1), 2)
        self.assertEqual(x.tolist(), [[0,1],[1,2],[2,3]])
        self.assertEqual(y.tolist(), [2,3,4])

    def test_scaling(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.csv"
            frame = pd.DataFrame({"Date":pd.date_range("2020-01-01", periods=5),
                                  "Close":[1,2,3,4,100]})
            frame.iloc[::-1].to_csv(path, index=False)
            values, _ = load_and_preprocess_data(path)
            self.assertGreater(values[-1,0], 1)
            frame.loc[1,"Date"] = frame.loc[0,"Date"]
            frame.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_and_preprocess_data(path)

    def test_synthetic_pipeline(self):
        import train
        import predict
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.csv"
            model = Path(folder) / "sample.keras"
            frame = pd.DataFrame({"Date":pd.date_range("2020-01-01", periods=100),
                                  "Close":100+np.sin(np.arange(100)/6)})
            frame.to_csv(path,index=False)
            train.DATA_PATH = predict.DATA_PATH = path
            train.MODEL_PATH = predict.MODEL_PATH = model
            train.main()
            report = json.loads(model.with_suffix(".metrics.json").read_text())
            self.assertEqual(report["holdout_rows"], 20)
            self.assertGreaterEqual(report["lstm_mae"], 0)
            expected = frame.Close.diff().abs().tail(20).mean()
            self.assertAlmostEqual(report["previous_close_mae"], expected)
            self.assertTrue(model.with_suffix(".json").is_file())
            frame.loc[99,"Close"] = 120
            frame.to_csv(path,index=False)
            predict.main()
