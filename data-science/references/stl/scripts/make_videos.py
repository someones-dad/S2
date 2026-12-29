"""STL分解の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

BOX = [0.08, 0.25, 0.86, 0.57]


def split(path):
    import numpy as np
    from analyze import loess, stl

    rng = np.random.default_rng(11)
    n, m7 = 140, 7
    t = np.arange(n)
    x = 60 + .16 * t + 5 * np.sin(t / 22) + np.tile([-6, -9, -5, -1, 3, 12, 6.], 20) + rng.normal(0, 2, n)
    x[80] -= 24
    trend, season, rest = stl(x, m7)

    def raw(fig, p):
        ax = fig.add_axes(BOX)
        k = max(2, int(n * ease(p)))
        ax.plot(x[:k], color=ds.INK, lw=2.5)
        ax.set(xlim=(0, n), ylim=(35, 105), xlabel="日", ylabel="売上（万円）", xticks=range(0, 141, 14))

    def window(fig, p):
        ax = fig.add_axes(BOX)
        y = x - season
        c = p * (n - 1)
        ax.scatter(t, y, s=30, color="#b5b5b5", lw=0)
        w = np.clip(1 - (abs(t - c) / 18) ** 3, 0, 1) ** 3 * (abs(t - c) < 18)
        ax.scatter(t, y, s=20 + 90 * w, color=ds.BLUE, alpha=np.clip(w, 0, 1), lw=0)
        k = max(2, int(c) + 1)
        ax.plot(t[:k], trend[:k], color=ds.ORANGE, lw=4)
        if p < 1:
            near = np.clip(np.array([c - 14, c + 14]), 0, n - 1)
            v = loess(trend, 9, near)
            ax.plot(near, v, color=ds.BLUE, lw=2)
        ax.set(xlim=(0, n), ylim=(35, 105), xlabel="日", ylabel="季節を除いた売上", xticks=range(0, 141, 14))

    def pieces(fig, p):
        shown = [("元の値", x, ds.INK), ("傾向", trend, ds.BLUE), ("季節", season, ds.ORANGE), ("残り", rest, "#8a8a8a")]
        for i, (name, v, color) in enumerate(shown):
            a = part(p, i * .22, i * .22 + .3)
            ax = fig.add_axes([.12, .695 - i * .165, .82, .14])
            ax.plot(v[:max(2, int(n * a))], color=color, lw=2)
            pad = 6
            ax.set(xlim=(0, n), ylim=(v.min() - pad, v.max() + pad), yticks=[], xticks=[])
            ax.text(-.015, .5, name, transform=ax.transAxes, ha="right", va="center", fontsize=17, color=color)
            if i == 3 and p == 1:
                ax.scatter([80], [rest[80]], s=220, facecolor="none", edgecolor=ds.ORANGE, lw=3)

    def use(fig, p):
        ax = fig.add_axes(BOX)
        ax.plot(x, color="#c9c9c9", lw=1.8, label="元の値")
        ax.plot(x - season * ease(p), color=ds.BLUE, lw=2.4, label="季節を除いた値")
        if p == 1:
            ax.annotate("80日目だけ大きく低い", (80, (x - season)[80]), xytext=(88, 44), fontsize=17, arrowprops={"arrowstyle": "->", "color": ds.ORANGE, "lw": 2}, color=ds.ORANGE)
        ax.set(xlim=(0, n), ylim=(35, 105), xlabel="日", ylabel="売上（万円）", xticks=range(0, 141, 14))
        ax.legend(frameon=False, fontsize=16, loc="upper left")

    assert abs(rest).argmax() == 80 and np.allclose(trend + season + rest, x)
    m = Movie(path)
    m.scene("1. 曜日の波で、本当の増減が見えにくい", "日ごとの売上です。週末に上がる波が大きく、伸びているのか、\n変わった日があったのかが、ひと目では分かりません。", raw, 3, 4)
    m.scene("2. 近くの点を重く見て、なめらかな線を引く", "少しずつずらしながら、近くの点に直線を当てはめてつなぎます（loess）。\nこの線が傾向です。同じ曜日どうしにも同じ計算をして、季節の形を求めます。", window, 6, 3.5)
    m.scene("3. 傾向・季節・残りの、3つに分かれる", "3つを足すと、元の値に戻ります。残りの丸は、曜日でも傾向でも説明できない日です。", pieces, 5, 5, poster=True)
    m.scene("4. 季節を除くと、本当の動きが見える", "曜日の波を引いた値なら、伸びの様子も、変わった日もはっきりします。\n予測や変化点の検知にも、この値を渡せます。", use, 3, 5)
    return m.close()


if __name__ == "__main__":
    build({"split": split}, Path(__file__).resolve().parents[1] / "assets")
