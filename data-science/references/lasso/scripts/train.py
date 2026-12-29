"""係数の絶対値に罰を与える回帰（ラッソ）で変数を絞り込み、選ばれやすさと精度を確かめる。

例: python train.py --data prepared --out results
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import linear_models  # noqa: E402

if __name__ == "__main__":
    linear_models.main("lasso", __doc__)
