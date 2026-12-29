"""学習済みのリッジ回帰で、新しいデータを予測する。

例: python predict.py new.csv --model results --out predictions.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import evaluation as ev  # noqa: E402
import linear_models  # noqa: E402

if __name__ == "__main__":
    ev.predict_main(__doc__, linear_models.predict_new)
