"""母集団平均: 全数のデータから平均を求め、抜き取りで調べるなら何件要るかを示す。

例: python analyze.py 全社員.csv --column 残業時間 --margin 1 --out results
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from stats_tools import Study, s  # noqa: E402

import numpy as np  # noqa: E402


def sample_size(sd: float, margin: float, total: int, z=1.96) -> int:
    """標本平均が、95%の確率で母集団平均±marginに入るのに必要な件数（有限母集団の補正つき）。"""
    first = (z * sd / margin) ** 2
    return min(total, int(np.ceil(first / (1 + (first - 1) / total))))


def main() -> None:
    study = Study(__doc__, "母集団平均", lambda p: p.add_argument("--margin", type=float, help="許せる誤差（列と同じ単位）。省略すると標準偏差の1割"))
    x = study.values(least=2)
    n, mean, sd, middle = len(x), x.mean(), x.std(), float(np.median(x))
    margin = study.args.margin or .1 * sd
    if margin <= 0:
        ds.fail("--margin には0より大きい値を指定してください。")
    rows = [[f"±{s(m)}", f"{sample_size(sd, m, n):,}件", f"{sample_size(sd, m, n) / n:.1%}"] for m in (margin / 2, margin, margin * 2)]
    trimmed = float(np.sort(x)[int(.05 * n):n - int(.05 * n)].mean())
    gap = (mean - middle) / sd

    fig, ax = study.plt.subplots(figsize=(8, 3.6))
    ax.hist(x, bins=min(50, max(10, int(n ** .5))), color=ds.PALE, edgecolor="white")
    ax.axvline(mean, color=ds.BLUE, lw=2.5, label=f"母集団平均 {s(mean)}")
    ax.axvline(middle, color=ds.ORANGE, lw=2, ls="--", label=f"中央値 {s(middle)}")
    ax.set(xlabel=study.name, ylabel="件数")
    ax.legend(frameon=False)
    study.report.figure(fig, "mean.png", "値の分布と平均", "平均と中央値が離れているときは、一部の大きな（小さな）値が平均を動かしています。")
    need = sample_size(sd, margin, n)
    size = min(need, n)
    draws = np.array([study.rng.choice(x, size, replace=False).mean() for _ in range(500)])
    fig, ax = study.plt.subplots(figsize=(8, 3.4))
    ax.hist(draws, bins=30, color=ds.PALE, edgecolor="white")
    ax.axvline(mean, color=ds.BLUE, lw=2.5)
    ax.set(xlabel=f"{size}件を抜き出したときの平均", ylabel="回数（500回中）")
    study.report.figure(fig, "sampling.png", "抜き取りで調べた場合の平均のぶれ", "このデータから無作為に抜き出すことを、500回繰り返した結果です。青い線が母集団平均です。")
    study.report.heading("抜き取りで調べるときに必要な件数", "全数を調べる代わりに無作為に抜き出す場合、95%の確率で誤差がこの範囲に収まる件数です。")
    study.report.table(["許せる誤差", "必要な件数", "全体に占める割合"], rows)
    if abs(gap) > .2:
        study.notes.append(f"平均（{s(mean)}）と中央値（{s(middle)}）が離れています。「ふつうの値」を伝えたいなら、中央値も添えてください。")
    study.notes.append("この値が母集団平均と言えるのは、データが対象の全てを含む場合だけです。一部を抜き出したデータなら sample-mean を使ってください。")
    study.finish(f"「{study.name}」の母集団平均は {s(mean)} です（全{n:,}件）。",
                 [f"中央値 {s(middle)} / 両端5%を除いた平均 {s(trimmed)} / 標準偏差 {s(sd)}",
                  f"抜き取りで調べるなら、±{s(margin)}に収めるのに{need:,}件（全体の{need / n:.0%}）"],
                 mean=mean, median=middle, trimmed_mean=trimmed, sd=sd, count=n, margin=margin, needed=need)


if __name__ == "__main__":
    main()
