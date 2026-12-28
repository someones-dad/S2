"""学習済みの線形モデルで、新しいデータを予測する。

例: python predict.py new.csv --model results --out predictions.csv
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import evaluation as ev  # noqa: E402

import numpy as np  # noqa: E402

import train  # noqa: E402


def predict(X, model_dir, transform, rows):
    model = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    pred = train.predict(transform["task"], np.array(model["coef"]), np.array(model["intercept"]), X)
    return ev.prediction_frame(transform["task"], transform["classes"], pred, rows)


if __name__ == "__main__":
    ev.predict_main(__doc__, predict)
