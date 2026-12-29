"""自己相関の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

BOX = [0.08, 0.25, 0.86, 0.57]


def shift(path):
    import numpy as np
    from stats_tools import acf

    rng = np.random.default_rng(5)
    week = np.array([-6, -9, -7, -2, 4, 13, 9.])
    n = 140
    x = 50 + np.tile(week, 20) + rng.normal(0, 4, n)
    r, edge = acf(x, 28), 1.96 / np.sqrt(n)

    def slide(fig, p, end=7):
        k = end * ease(p)
        ax = fig.add_axes([.06, .25, .53, .55])
        t = np.arange(42)
        ax.plot(t, x[:42], color=ds.BLUE, lw=3, label="元の売上")
        ax.plot(t + k, x[:42], color=ds.ORANGE, lw=2.5, ls="--", label=f"{k:.0f}日ずらした売上")
        ax.set(xlim=(0, 42), ylim=(25, 88), xlabel="日", yticks=[], xticks=range(0, 43, 7))
        ax.legend(frameon=False, fontsize=15, ncol=2, loc="upper left")
        j = int(round(k))
        bx = fig.add_axes([.68, .25, .27, .48])
        bx.scatter(x[:n - j] if j else x, x[j:], s=26, color=ds.BLUE, alpha=.6, lw=0)
        bx.set(xlabel=f"{j}日前の売上", ylabel="当日の売上", xticks=[], yticks=[])
        bx.set_title(f"相関 {r[j]:.2f}", fontsize=20, loc="left", color=ds.ORANGE)

    def bars(fig, p):
        ax = fig.add_axes(BOX)
        k = max(1, int(28 * ease(p)))
        lag = np.arange(1, k + 1)
        ax.axhspan(-edge, edge, color=ds.PALE, alpha=.6, lw=0)
        ax.bar(lag, r[1:k + 1], color=[ds.ORANGE if i % 7 == 0 else ds.BLUE for i in lag], width=.65)
        ax.axhline(0, color=ds.INK, lw=1)
        ax.set(xlim=(0, 29), ylim=(-.7, 1), xticks=[1, 7, 14, 21, 28], xlabel="何日前か", ylabel="自己相関")

    walk = rng.normal(0, 1, 200).cumsum()
    noise = rng.normal(0, 1, 200)

    def kinds(fig, p):
        for i, (v, name) in enumerate(((noise, "でたらめな値"), (walk, "ゆっくり動く値"))):
            ax = fig.add_axes([.07 + .47 * i, .55, .41, .24])
            ax.plot(v[:max(2, int(200 * ease(p)))], color=ds.BLUE, lw=2)
            ax.set(xlim=(0, 200), ylim=(v.min(), v.max()), xticks=[], yticks=[])
            ax.set_title(name, loc="left", fontsize=17)
            bx = fig.add_axes([.07 + .47 * i, .22, .41, .24])
            q = acf(v, 25)[1:]
            bx.axhspan(-1.96 / 200 ** .5, 1.96 / 200 ** .5, color=ds.PALE, alpha=.6, lw=0)
            bx.bar(range(1, 26), q * ease(p), color=ds.ORANGE, width=.65)
            bx.set(ylim=(-.3, 1), yticks=[0, 1], xticks=[1, 10, 20])

    assert r[7] > .6 and r[7] == r[1:].max()
    m = Movie(path)
    m.scene("1. ずらした自分と、重ねてみる", "日ごとの売上です。同じグラフを右へずらしていくと、7日ずらした所で山と谷が重なります。\n重なり具合を相関で表したものが、自己相関です。", slide, 6, 5)
    m.scene("2. ずらす日数ごとに並べると、周期が見える", "7、14、21日前の棒が高いので、1週間の周期があると分かります。\n水色の帯は、つながりがなくても偶然で出る範囲です。", bars, 4, 5.5, poster=True)
    m.scene("3. 棒の並び方で、性質が分かる", "でたらめな値では、どの棒も帯の中です。過去から予測する手がかりはありません。\nゆっくり動く値では、棒がなかなか減りません。差を取ってから見直します。", kinds, 4, 5.5)
    return m.close()


if __name__ == "__main__":
    build({"shift": shift}, Path(__file__).resolve().parents[1] / "assets")
