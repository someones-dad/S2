"""最尤法の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

BOX = [0.08, 0.25, 0.86, 0.57]


def climb(path):
    import numpy as np
    from distributions import FAMILIES
    from scipy import stats

    rng = np.random.default_rng(14)
    x = np.array([42., 47, 51, 53, 58, 61])
    mean, sd = x.mean(), x.std()
    grid = np.linspace(20, 85, 400)
    log = lambda m, s: stats.norm.logpdf(x, m, s).sum()  # noqa: E731
    centers = np.linspace(35, 70, 200)
    values = np.array([log(c, sd) for c in centers])
    life = 1000 * rng.weibull(1.8, 400)
    names = ["normal", "exponential", "weibull"]
    fits = {k: FAMILIES[k].estimate(life) for k in names}
    aic = {k: 2 * len(fits[k]) - 2 * FAMILIES[k].log(life, fits[k]).sum() for k in names}

    def bell(ax, m, s):
        d = stats.norm.pdf(grid, m, s)
        ax.fill_between(grid, d, color=ds.PALE)
        ax.plot(grid, d, color=ds.BLUE, lw=3)
        for v in x:
            h = stats.norm.pdf(v, m, s)
            ax.plot([v, v], [0, h], color=ds.ORANGE, lw=4)
            ax.scatter([v], [0], s=130, color=ds.INK, zorder=4, clip_on=False)
        ax.set(xlim=(20, 85), ylim=(0, .1), yticks=[], xlabel="待ち時間（秒）")

    def first(fig, p):
        bell(fig.add_axes(BOX), 36, 7)
        fig.text(.93, .74, f"線の長さを全部掛けた値の対数 {log(36, 7):.1f}", ha="right", fontsize=19)

    def slide(fig, p):
        c = 35 + 34.9 * min(1, p / .7) if p < .72 else 69.9 + (mean - 69.9) * part(p, .72, 1)
        bell(fig.add_axes([.06, .25, .42, .55]), c, sd)
        ax = fig.add_axes([.57, .25, .38, .55])
        k = np.searchsorted(centers, c) + 1
        seen = k if p < .7 else 200
        ax.plot(centers[:seen], values[:seen], color=ds.BLUE, lw=3.5)
        ax.scatter([centers[min(k, 200) - 1]], [values[min(k, 200) - 1]], s=120, color=ds.BLUE, zorder=3)
        ax.set(xlim=(35, 70), ylim=(values.min() - 1, values.max() + 2), xlabel="山の中心", ylabel="対数尤度")

    def best(fig, p):
        t = ease(p)
        s = 14 + (sd - 14) * t
        bell(fig.add_axes(BOX), mean, s)
        fig.text(.93, .74, f"中心 {mean:.0f}　広がり {s:.1f}　対数尤度 {log(mean, s):.1f}", ha="right", fontsize=20)

    def types(fig, p):
        ax = fig.add_axes(BOX)
        ax.hist(life, 30, density=True, color="#e2e2e2", edgecolor="white")
        g = np.linspace(1, life.max(), 400)
        for i, (k, color) in enumerate(zip(names, ("#8a8a8a", ds.ORANGE, ds.BLUE))):
            if p > i / 3:
                ax.plot(g, FAMILIES[k].freeze(fits[k]).pdf(g), color=color, lw=3.5, label=f"{FAMILIES[k].name}（AIC {aic[k]:,.0f}）")
        ax.legend(frameon=False, fontsize=17)
        ax.set(xlabel="部品の寿命（時間）", yticks=[])

    assert min(aic, key=aic.get) == "weibull"
    m = Movie(path)
    m.scene("1. 山を置き、データの起きやすさを測る", "黒い点がデータ、オレンジの線がその値の起きやすさです。\nこの山はデータから外れているので、右の点ほど線が短く、起きにくいデータになっています。", first, .1, 5.5)
    m.scene("2. 中心を動かし、最も起きやすい所を探す", "全ての線の長さを掛けた値（尤度）が、最も大きくなる中心を探します。\n掛け算は数が小さくなりすぎるので、対数にして足し算で計算します。", slide, 7, 3)
    m.scene("3. 広がりも合わせると、最尤推定になる", "中心はデータの平均、広がりは標本分散の平方根になりました。\n正規分布の場合は、探さなくても計算式で求まります。", best, 3, 5, poster=True)
    m.scene("4. 分布の型も、同じ考え方で選べる", "それぞれの型で最も合う形を求め、当てはまりを比べます。\nAICは小さいほど良い指標です。この寿命データでは、ワイブル分布が選ばれました。", types, 3, 5.5)
    return m.close()


if __name__ == "__main__":
    build({"climb": climb}, Path(__file__).resolve().parents[1] / "assets")
