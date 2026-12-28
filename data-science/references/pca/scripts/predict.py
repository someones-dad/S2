"""新しいデータを、求めておいた主成分の軸に写す。

例: python predict.py new.csv --model results --out scores.csv
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import evaluation as ev  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def predict(X, model_dir, transform, rows):
    model = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    scores = (X - np.array(model["mean"])) @ np.array(model["axes"]).T
    return pd.DataFrame({"元データの行番号（0始まり）": rows,
                         **{f"第{i + 1}主成分": scores[:, i] for i in range(scores.shape[1])}})


if __name__ == "__main__":
    ev.predict_main(__doc__, predict)
