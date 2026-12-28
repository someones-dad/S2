"""新しいデータの異常スコアを、学習済みの森で求める。

例: python predict.py new.csv --model results --out scores.csv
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
    with np.load(model_dir / "model.npz", allow_pickle=False) as saved:
        model = dict(saved)
    score = train.anomaly_score(model, X)
    flagged = score >= float(model["threshold_score"])
    names, texts = transform["feature_names"], np.full(len(X), "", dtype=object)
    picks = np.flatnonzero(flagged)[:200]
    if len(picks):
        for i, js in zip(picks, train.reasons(model, X, picks, model["center"])):
            texts[i] = "、".join(f"{names[j]}={ds.short(X[i, j])}" for j in js) or "変数の組み合わせ"
    return pd.DataFrame({"元データの行番号（0始まり）": rows, "異常スコア": score, "候補": flagged, "主な理由": texts})


if __name__ == "__main__":
    ev.predict_main(__doc__, predict)
