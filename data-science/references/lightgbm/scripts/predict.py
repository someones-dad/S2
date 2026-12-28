"""学習済みモデルで、新しいデータを予測する。学習時と同じ変換を自動でかける。

例: python predict.py new.csv --model results --out predictions.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
import evaluation as ev  # noqa: E402


def predict(X, model_dir, transform, rows):
    import numpy as np
    model = ds.import_lightgbm().Booster(model_file=str(model_dir / "model.txt"))
    return ev.prediction_frame(transform["task"], transform["classes"], np.asarray(model.predict(X)), rows)


if __name__ == "__main__":
    ds.import_lightgbm()  # 起動し直すことがあるため、必ず最初に呼ぶ
    ev.predict_main(__doc__, predict)
