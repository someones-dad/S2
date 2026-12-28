"""新しいデータを、学習済みのグループに割り当てる。

例: python predict.py new.csv --model results --out groups.csv
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import evaluation as ev  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def predict(X, model_dir, transform, rows):
    centers = np.array(json.loads((model_dir / "model.json").read_text(encoding="utf-8"))["centers"])
    distance = np.column_stack([np.linalg.norm(X - c, axis=1) for c in centers])
    return pd.DataFrame({"元データの行番号（0始まり）": rows, "グループ": distance.argmin(axis=1) + 1,
                         "中心からの距離": distance.min(axis=1)})


if __name__ == "__main__":
    ev.predict_main(__doc__, predict)
