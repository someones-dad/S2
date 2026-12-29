"""新しいデータを、見つけたグループに割り当てる。どのグループからも遠ければ外れ値とする。

例: python predict.py new.csv --model results --out groups.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
import evaluation as ev  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import train  # noqa: E402


def predict(X, model_dir, transform, rows):
    if not (model_dir / "model.npz").is_file():
        ds.fail("グループが見つからなかった結果のため、割り当てられません。")
    with np.load(model_dir / "model.npz", allow_pickle=False) as saved:
        labels, distance = train.assign(X, dict(saved))
    return pd.DataFrame({"元データの行番号（0始まり）": rows, "最も近い点までの距離": distance,
                         "グループ": np.where(labels < 0, "外れ値", (labels + 1).astype(str))})


if __name__ == "__main__":
    ev.predict_main(__doc__, predict)
