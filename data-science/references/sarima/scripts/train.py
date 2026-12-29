"""1周期前との関係も使うARIMAで、周期のある時系列のこの先を幅つきで予測する。

次数は自動で選ぶ。過去の時点に立って先を予測し、実際と比べることを繰り返して（バックテスト）、精度を確かめる。

例: python train.py --data prepared --out results
    python train.py --data prepared --out results --steps 12 --season 12
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import arima  # noqa: E402

if __name__ == "__main__":
    arima.main("sarima", "SARIMA", __doc__)
