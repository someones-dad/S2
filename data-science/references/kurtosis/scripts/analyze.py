"""尖度: 極端な値がどれだけ出やすいか（分布の裾の重さ）を、正規分布と比べる。

例: python analyze.py returns.csv --column 日次の変化率 --out results
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from stats_tools import Study, s  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402


def excess(x: np.ndarray) -> float:
    """正規分布を0とする尖度（偏りを補正した値）。"""
    return float(stats.kurtosis(x, bias=False))


def main() -> None:
    study = Study(__doc__, "尖度")
    x = study.values(least=20)
    n, value = len(x), excess(x)
    # 同じ件数の正規分布なら、偶然でどこまでぶれるか
    chance = np.percentile(stats.kurtosis(study.rng.normal(size=(2000, n)) if n <= 5000 else study.rng.normal(size=(200, n)), axis=1, bias=False), [2.5, 97.5])
    z = (x - x.mean()) / x.std()
    rows = [[f"{k}倍", f"{np.mean(abs(z) > k):.2%}", f"{2 * stats.norm.sf(k):.2%}", int((abs(z) > k).sum())] for k in (2, 3, 4)]
    without = excess(np.delete(x, abs(z).argmax()))
    kind = "heavy" if value > chance[1] else "light" if value < chance[0] else "normal"
    verdict = {"heavy": f"尖度は {value:.2f} で、正規分布（0）より極端な値が出やすいデータです。",
               "light": f"尖度は {value:.2f} で、正規分布（0）より極端な値が出にくいデータです。",
               "normal": f"尖度は {value:.2f} で、正規分布（0）と違うとは言えません。"}[kind]
    fig, axes = study.plt.subplots(1, 2, figsize=(10, 3.8))
    edges = np.linspace(-5, 5, 41)
    axes[0].hist(np.clip(z, -5, 5), bins=edges, density=True, color=ds.PALE, edgecolor="white")
    grid = np.linspace(-5, 5, 200)
    axes[0].plot(grid, stats.norm.pdf(grid), color=ds.ORANGE, lw=2, label="正規分布")
    axes[0].set(xlabel="平均から標準偏差の何倍離れているか", ylabel="密度", title="値の分布（±5倍より外は端にまとめた）")
    axes[0].legend(frameon=False)
    (a, b), _ = stats.probplot(z)
    axes[1].plot(a, a, color=ds.ORANGE, lw=2)
    axes[1].scatter(a, b, s=12, color=ds.BLUE, alpha=.6, lw=0)
    axes[1].set(xlabel="正規分布ならこの値", ylabel="実際の値", title="裾の比較")
    fig.tight_layout()
    study.report.figure(fig, "tail.png", "正規分布との違い", "右の図で、点が両端で線から大きく外れていれば（左下が下に、右上が上に）、極端な値が出やすい分布です。")
    study.report.heading("極端な値の割合", "標準偏差の何倍も離れた値が、正規分布の場合と比べてどれだけあるかです。")
    study.report.table(["平均からの距離", "このデータ", "正規分布", "件数"], rows)
    if abs(value - without) > max(1, .5 * abs(value)):
        study.notes.append(f"最も離れた1件（{s(x[abs(z).argmax()])}）を除くと、尖度は {without:.2f} に変わります。その値が正しいかを先に確かめてください。")
    if n < 200:
        study.notes.append(f"{n}件では尖度のぶれが大きく、正規分布でも {chance[0]:.2f} 〜 {chance[1]:.2f} の範囲で動きます。")
    if kind == "light":
        study.notes.append("山が2つある分布でも、尖度は低くなります。kernel-density で形を確かめてください。")
    study.finish(verdict, [f"同じ{n:,}件の正規分布なら、95%は {chance[0]:.2f} 〜 {chance[1]:.2f} に入る",
                           f"標準偏差の3倍を超える値: {rows[1][3]}件（{rows[1][1]}、正規分布なら{rows[1][2]}）"],
                 kurtosis=value, kurtosis_plus3=value + 3, chance=list(chance), kind=kind, without_top=without, count=n)


if __name__ == "__main__":
    main()
