"""学習済みのランダムフォレストで、新しいデータを予測する。

例: python predict.py new.csv --model results --out predictions.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import evaluation as ev  # noqa: E402
import trees  # noqa: E402

import numpy as np  # noqa: E402


def predict(X, model_dir, transform, rows):
    with np.load(model_dir / "model.npz", allow_pickle=False) as saved:
        model = dict(saved)
    return ev.prediction_frame(transform["task"], transform["classes"], trees.predict(model, X, transform["task"]), rows)


if __name__ == "__main__":
    ev.predict_main(__doc__, predict)
