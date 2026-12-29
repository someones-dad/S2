"""標本平均の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

BOX = [0.08, 0.25, 0.86, 0.57]


def sampling(path):
    import numpy as np
    from analyze import interval

    rng = np.random.default_rng(12)
    truth = 60.0
    draw = lambda n: rng.gamma(9, truth / 9, n)  # noqa: E731
    people = draw(5000)
    truth = people.mean()
    sets = [rng.choice(people, 25) for _ in range(60)]
    found = [interval(v) for v in sets]
    hit = [abs(m - truth) <= h for m, _, h in found]
    sizes = {n: np.array([rng.choice(people, n).mean() for _ in range(3000)]) for n in (10, 40, 160)}

    def one(fig, p):
        ax = fig.add_axes(BOX)
        ax.hist(people, bins=60, color="#e2e2e2", weights=np.full(5000, 1 / 5000 * 8))
        k = max(1, int(25 * ease(p)))
        ax.scatter(sets[0][:k], np.full(k, .03), s=90, color=ds.BLUE, alpha=.8, lw=0, zorder=3)
        ax.axvline(truth, color=ds.ORANGE, lw=2.5)
        ax.text(truth - 1.5, .47, "全体の平均（ふだんは分からない）", color=ds.ORANGE, fontsize=16, ha="right")
        if p == 1:
            ax.axvline(sets[0].mean(), color=ds.BLUE, lw=2.5, ls="--")
            ax.text(sets[0].mean() + 1.5, .41, "25人の平均", color=ds.BLUE, fontsize=16)
        ax.set(xlabel="満足度（点）", yticks=[], ylim=(0, .52), xlim=(0, 140))

    def many(fig, p):
        ax = fig.add_axes(BOX)
        for i, (n, color) in enumerate(zip(sizes, ("#b9b9b9", "#84b9f3", ds.BLUE))):
            t = part(p, i * .3, .4 + i * .3)
            if t:
                h, e = np.histogram(sizes[n], np.linspace(40, 80, 81), density=True)
                ax.stairs(h * t, e, color=color, lw=3, label=f"{n}人ずつ調べた場合")
        ax.axvline(truth, color=ds.ORANGE, lw=2.5)
        ax.set(xlabel="標本平均", yticks=[], ylim=(0, .32), xlim=(40, 80))
        ax.legend(frameon=False, loc="upper left")

    def bars(fig, p):
        ax = fig.add_axes(BOX)
        k = max(1, int(60 * p))
        for i in range(k):
            m, _, h = found[i]
            ax.plot([i, i], [m - h, m + h], color=ds.BLUE if hit[i] else ds.ORANGE, lw=4 if not hit[i] else 2.5)
            ax.scatter([i], [m], s=22, color=ds.BLUE if hit[i] else ds.ORANGE, zorder=3)
        ax.axhline(truth, color=ds.INK, lw=1.5, ls="--")
        ax.set(xlim=(-1, 60), ylim=(38, 84), xlabel="調査の回（1本が、25人を調べた1回分）", ylabel="平均と95%の幅", xticks=[])

    m = Movie(path)
    m.scene("1. 一部の人の平均から、全体の平均を見積もる", "灰色が全体5,000人の分布、青が無作為に選んだ25人です。\n標本平均は全体の平均に近いものの、ぴったりとは一致しません。", one, 3, 4.5)
    m.scene("2. 件数を4倍にすると、ぶれは半分になる", "調査を3,000回ずつ繰り返したときの、平均の散らばりです。\nぶれの大きさ（標準誤差）は、件数の平方根に反比例します。", many, 4, 5, poster=True)
    m.scene("3. 平均には、95%の幅を付けて伝える", f"60回の調査それぞれに幅を付けました。破線が全体の平均です。60回のうち{sum(hit)}回で、\n幅の中に入りました（オレンジが外れた回）。長く繰り返すと、約95%で当たります。", bars, 5, 5)
    return m.close()


if __name__ == "__main__":
    build({"sampling": sampling}, Path(__file__).resolve().parents[1] / "assets")
