"""密度比推定の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

BOX = [0.08, 0.25, 0.86, 0.57]


def ratio(path):
    import numpy as np
    from analyze import fit
    from scipy import stats

    rng = np.random.default_rng(7)
    old, new = rng.normal(35, 9, 400), rng.normal(46, 7, 300)
    middle, spread = old.mean(), old.std()
    z = lambda v: ((v - middle) / spread)[:, None]  # noqa: E731
    grid = np.linspace(12, 66, 300)
    guess = fit(z(old), z(new), rng)[0]
    curve, weight = guess(z(grid)), guess(z(old))
    truth = stats.norm.pdf(grid, 46, 7) / stats.norm.pdf(grid, 35, 9)
    spend = lambda a: 20 + 1.1 * a  # noqa: E731
    pay = spend(old) + rng.normal(0, 6, 400)
    plain, fixed, real = pay.mean(), np.average(pay, weights=weight), (spend(new)).mean()
    bins = np.arange(12, 69, 3)

    def two(fig, p):
        ax = fig.add_axes(BOX)
        ax.hist(old, bins, density=True, color="#bdbdbd", alpha=.8, label="学習データの客")
        if p > .3:
            h, e = np.histogram(new, bins, density=True)
            ax.stairs(h * part(p, .3, 1), e, fill=True, color=ds.BLUE, alpha=.5, label="これから来る客")
        ax.legend(frameon=False, fontsize=17, loc="upper left")
        ax.set(xlabel="年齢", yticks=[], ylim=(0, .075), xlim=(12, 66))

    def direct(fig, p):
        ax = fig.add_axes(BOX)
        k = max(2, int(300 * ease(p)))
        ax.plot(grid[:k], curve[:k], color=ds.ORANGE, lw=4, label="推定した密度比")
        ax.plot(grid[:k], np.minimum(truth, 8)[:k], color="#8a8a8a", lw=2.5, ls=":", label="本当の比（人工データなので分かる）")
        ax.axhline(1, color=ds.INK, lw=1.5, ls="--")
        ax.text(12.5, 1.12, "1倍 = 同じ出やすさ", fontsize=15)
        ax.set(xlabel="年齢", ylabel="これから ÷ 学習（倍）", ylim=(0, 6), xlim=(12, 66))
        ax.legend(frameon=False, fontsize=16, loc="upper left", bbox_to_anchor=(0, .97))

    def weigh(fig, p):
        ax = fig.add_axes(BOX)
        t = ease(p)
        w = 1 + (weight / weight.mean() - 1) * t
        ax.hist(old, bins, density=True, weights=w, color=ds.ORANGE if t > .5 else "#bdbdbd", alpha=.75, label="重みを付けた学習データ")
        h, e = np.histogram(new, bins, density=True)
        ax.stairs(h, e, color=ds.BLUE, lw=3, label="これから来る客")
        ax.legend(frameon=False, fontsize=17, loc="upper left")
        ax.set(xlabel="年齢", yticks=[], ylim=(0, .075), xlim=(12, 66))

    def answer(fig, p):
        ax = fig.add_axes([.34, .27, .58, .5])
        v = [real, fixed, plain]
        ax.barh(range(3), np.array(v) * ease(p), color=[ds.BLUE, ds.ORANGE, "#bdbdbd"], height=.55)
        ax.set_yticks(range(3), ["これから来る客の平均", "重みを付けて計算", "学習データの平均"])
        for i, q in enumerate(v):
            if p == 1:
                ax.text(q + 1, i, f"{q:.0f}千円", va="center", fontsize=20)
        ax.grid(axis="y", visible=False)
        ax.set(xlim=(0, 90), xlabel="購入額の見積もり（千円）")

    assert abs(fixed - real) < abs(plain - real) / 2
    m = Movie(path)
    m.scene("1. 学習データと、これからの客がずれている", "学習データには若い人が多く、これから来る客は年齢が高めです。\n学習データのまま計算すると、若い人に合わせた答えになってしまいます。", two, 3, 5)
    m.scene("2. 「何倍出やすいか」を、直接求める", "2つの分布を別々に求めて割ると、分母が小さい所で値が暴れます。\n密度比推定は、比そのものを直接当てはめます。ただし、データの少ない右端では外れます。", direct, 4, 5.5, poster=True)
    m.scene("3. 比を重みにすると、分布がそろう", "これから多く来る年齢の人を重く、少ない年齢の人を軽く数えます。\n学習データの分布が、これから来る客の分布に近づきました。", weigh, 4, 5)
    m.scene("4. 重みを付けた計算は、本当の値に近づく", "年齢が高いほど購入額が多いデータの例です。重みを付けると、ずれの大半が直ります。\nただし、学習データに全くいない年齢の客は、重みでは補えません。", answer, 2, 5.5)
    return m.close()


if __name__ == "__main__":
    build({"ratio": ratio}, Path(__file__).resolve().parents[1] / "assets")
