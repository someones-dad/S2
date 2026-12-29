"""不偏分散の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

BOX = [0.08, 0.25, 0.86, 0.57]


def divide(path):
    import numpy as np

    rng = np.random.default_rng(8)
    sd, n = 3.0, 4
    trials = rng.normal(50, sd, (20000, n))
    plain, fixed = trials.var(1), trials.var(1, ddof=1)
    run = np.arange(1, 20001)
    one = trials[(trials.mean(1) - 50 > 1.8) & (trials.mean(1) - 50 < 2.4)][0]
    sizes = np.arange(2, 41)

    def near(fig, p):
        ax = fig.add_axes(BOX)
        grid = np.linspace(40, 62, 300)
        ax.fill_between(grid, np.exp(-.5 * ((grid - 50) / sd) ** 2), color="#e6e6e6")
        for v in one:
            ax.scatter([v], [.12], s=240, color=ds.BLUE, zorder=4)
        ax.axvline(50, color=ds.INK, lw=2.5)
        ax.text(49.7, 1.05, "全体の平均", ha="right", fontsize=17)
        t = ease(p)
        c = one.mean()
        ax.axvline(c, color=ds.ORANGE, lw=2.5, ymax=.9 * t)
        if t == 1:
            ax.text(c + .3, 1.05, "4個の平均", color=ds.ORANGE, fontsize=17)
            ax.text(60.5, .62, f"差の2乗の合計\n全体の平均から {((one - 50) ** 2).sum():.0f}\n4個の平均から {((one - c) ** 2).sum():.0f}", ha="right", fontsize=17, linespacing=1.7)
        ax.set(xlabel="重さ（g）", yticks=[], ylim=(0, 1.2), xlim=(40, 61))

    def average(fig, p):
        ax = fig.add_axes(BOX)
        k = max(20, int(20000 ** (.35 + .65 * p)))
        for v, color, name in ((fixed, ds.BLUE, "3（n−1）で割る"), (plain, ds.ORANGE, "4（n）で割る")):
            path_ = np.cumsum(v)[:k] / run[:k]
            ax.plot(run[:k], path_, color=color, lw=3)
            ax.text(run[k - 1] * 1.1, path_[-1] + .45, name, color=color, va="center", fontsize=17)
        ax.axhline(9, color=ds.INK, ls="--", lw=1.8)
        ax.text(190000, 8.4, "本当の分散 9", fontsize=16, ha="right")
        ax.set(xscale="log", xlim=(10, 200000), ylim=(4, 13), xlabel="繰り返した回数", ylabel="分散の平均")

    def shrink(fig, p):
        ax = fig.add_axes(BOX)
        k = max(2, int(len(sizes) * ease(p)))
        ax.bar(sizes[:k], 1 - 1 / sizes[:k], color=ds.ORANGE, alpha=.75, width=.7)
        ax.axhline(1, color=ds.INK, ls="--", lw=1.8)
        for q in (2, 5, 10, 30):
            if q < 2 + k:
                ax.text(q, 1.03, f"{1 - 1 / q:.0%}", ha="center", fontsize=15)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set(xlabel="件数 n", ylabel="nで割った場合の平均的な大きさ", ylim=(0, 1.12), xlim=(1, 41))

    m = Movie(path)
    m.scene("1. 手元の平均は、手元のデータに寄っている", "4個だけ抜き取りました。4個の平均は、この4個に最も近い位置にあります。\nそのため、差の2乗は、本当の平均から測るよりも小さくなります。", near, 2.5, 5)
    m.scene("2. nで割ると小さめ、n−1で割るとちょうどよい", "「4個を抜き取って分散を求める」を2万回繰り返しました。\n1つ減らして割ると、小さくなった分がちょうど補われます。", average, 5, 5, poster=True)
    m.scene("3. 件数が多ければ、違いはほとんどない", "棒は、nで割ったときに本当の何%になるかです。5件では80%、30件なら97%です。\n件数が少ないときほど、n−1で割る意味があります。", shrink, 3, 5)
    return m.close()


if __name__ == "__main__":
    build({"divide": divide}, Path(__file__).resolve().parents[1] / "assets")
