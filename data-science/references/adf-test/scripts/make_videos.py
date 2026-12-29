"""ADF検定の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

BOX = [0.08, 0.25, 0.86, 0.57]


def roots(path):
    import numpy as np
    from analyze import adf

    rng = np.random.default_rng(21)
    n = 200

    def make(phi, e):
        x = np.zeros(len(e))
        for t in range(1, len(e)):
            x[t] = phi * x[t - 1] + e[t]
        return x
    noise = rng.normal(size=(3, n))
    calm, walk = [make(.6, e) for e in noise], [make(1, e) for e in noise]
    a, b, c = adf(calm[0]), adf(walk[0]), adf(np.diff(walk[0]))
    null = np.array([adf(v)["t"] for v in rng.normal(size=(400, 100)).cumsum(1)])

    def paths(fig, p):
        for i, (group, name) in enumerate(((calm, "元の水準へ戻る（定常）"), (walk, "どこへでも動いていく（単位根）"))):
            ax = fig.add_axes([.07 + .47 * i, .25, .41, .53])
            k = max(2, int(n * ease(p)))
            for v, color in zip(group, (ds.BLUE, "#84b9f3", "#a9a9a9")):
                ax.plot(v[:k], color=color, lw=2.2)
            ax.axhline(0, color=ds.INK, lw=1, ls="--")
            top = max(abs(v).max() for v in walk) * 1.05
            ax.set(xlim=(0, n), ylim=(-top, top), xlabel="時点", yticks=[])
            ax.set_title(name, loc="left", fontsize=18)

    def pull(fig, p):
        for i, (v, name) in enumerate(((calm[0], "定常"), (walk[0], "単位根"))):
            ax = fig.add_axes([.09 + .47 * i, .25, .38, .53])
            d = np.diff(v)
            k = max(3, int((n - 1) * ease(p)))
            ax.scatter(v[:k], d[:k], s=26, color=ds.BLUE, alpha=.55, lw=0)
            if p == 1:
                s, q = np.polyfit(v[:-1], d, 1)
                g = np.array([v.min(), v.max()])
                ax.plot(g, s * g + q, color=ds.ORANGE, lw=4)
                ax.set_title(f"{name}（傾き {s:.2f}）", loc="left", fontsize=18)
            ax.axhline(0, color=ds.INK, lw=1)
            ax.set(xlabel="いまの水準", ylabel="次の動き" if i == 0 else "", yticks=[], ylim=(-3.6, 3.6))

    def judge(fig, p):
        ax = fig.add_axes(BOX)
        k = max(20, int(400 * ease(p)))
        ax.hist(null[:k], np.linspace(-5, 2, 36), color="#cfcfcf", weights=np.full(k, 1 / k))
        ax.axvline(b["edge"], color=ds.INK, ls="--", lw=2)
        ax.text(b["edge"] - .08, .125, "5%の境目\nこれより左なら定常とみなす", ha="right", fontsize=16, linespacing=1.6)
        if p == 1:
            for r, color, name in ((a, ds.BLUE, "左の系列"), (b, ds.ORANGE, "右の系列")):
                ax.axvline(r["t"], color=color, lw=4)
                ax.text(r["t"] + .1, .155, f"{name} {r['t']:.1f}", color=color, fontsize=17)
        ax.set(xlabel="検定統計量（傾きが0よりどれだけ小さいか）", yticks=[], ylim=(0, .17), xlim=(min(-9, a["t"] - .8), 2))

    def diff(fig, p):
        v = walk[0]
        ax = fig.add_axes([.07, .25, .41, .53])
        ax.plot(v, color=ds.ORANGE, lw=2.2)
        ax.set(yticks=[], xlabel="時点")
        ax.set_title(f"元の値（p値 {b['p']:.2f}）", loc="left", fontsize=18)
        bx = fig.add_axes([.54, .25, .41, .53])
        k = max(2, int((n - 1) * ease(p)))
        bx.plot(np.diff(v)[:k], color=ds.BLUE, lw=2)
        bx.axhline(0, color=ds.INK, lw=1, ls="--")
        bx.set(xlim=(0, n), ylim=(-4, 4), yticks=[], xlabel="時点")
        bx.set_title("1つ前との差（p値 0.001未満）", loc="left", fontsize=18)

    assert a["p"] < .05 < b["p"] and c["p"] < .001
    m = Movie(path)
    m.scene("1. 戻ってくる系列と、戻らない系列", "どちらも、同じ偶然の動きから作った時系列です。左は離れても元の水準へ戻り、\n右は動いた分がそのまま残ります。右のような系列では、過去の平均が先の目安になりません。", paths, 4, 5.5, poster=True)
    m.scene("2. 「引き戻す力」があるかを見る", "横軸がいまの水準、縦軸が次の動きです。左は、高いと下がり、低いと上がります。\nADF検定は、この傾きが0よりはっきり小さいかを調べます。", pull, 3, 5.5)
    m.scene("3. 戻らない系列で出る値と比べる", "灰色は、戻らない系列400本で計算した値です。ふつうの検定の表は使えないため、\n専用の境目と比べます。右の系列は、灰色の中に埋もれています。", judge, 3, 6)
    m.scene("4. 差を取ると、落ち着く", "戻らない系列でも、1つ前との差にすると、0のまわりを行き来する系列になります。\nARIMAは、この形にしてから予測します。", diff, 3, 5)
    return m.close()


if __name__ == "__main__":
    build({"roots": roots}, Path(__file__).resolve().parents[1] / "assets")
