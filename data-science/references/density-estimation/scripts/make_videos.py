"""確率密度推定の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

BOX = [0.08, 0.25, 0.86, 0.57]


def density(path):
    import numpy as np
    from distributions import FAMILIES, choose_width, kernel_log

    rng = np.random.default_rng(6)
    x = rng.gamma(3, 700, 500)
    grid = np.linspace(1, 7000, 500)
    fam = FAMILIES["gamma"]
    formula = np.exp(fam.log(grid, fam.estimate(x)))
    bell = np.exp(FAMILIES["normal"].log(grid, FAMILIES["normal"].estimate(x)))
    curve = np.exp(kernel_log(grid, x, choose_width(x, rng)[0], 0.0))
    inside = (grid >= 1000) & (grid <= 3000)
    share = float(np.trapezoid(formula[inside], grid[inside]))

    def frame(fig):
        ax = fig.add_axes(BOX)
        ax.set(xlim=(0, 7000), ylim=(0, 4.6e-4), yticks=[], xlabel="1回の購入額（円）", ylabel="出やすさ（確率密度）")
        return ax

    def boxes(fig, p):
        ax = frame(fig)
        for width, start in ((1400, 0), (500, .33), (100, .66)):
            if p > start:
                keep = width
        h, e = np.histogram(x, np.arange(0, 7001, keep), density=True)
        ax.stairs(np.minimum(h, 4.5e-4), e, fill=True, color="#c9c9c9", edgecolor="white")
        ax.text(6900, 4.1e-4, f"箱の幅 {keep:,}円", ha="right", fontsize=20)

    def lines(fig, p):
        ax = frame(fig)
        ax.hist(x, np.arange(0, 7001, 350), density=True, color="#e4e4e4", edgecolor="white")
        k = max(2, int(500 * ease(p)))
        ax.plot(grid[:k], bell[:k], color="#8a8a8a", lw=3, ls=":", label="型を決める（正規分布）")
        ax.plot(grid[:k], formula[:k], color=ds.ORANGE, lw=3.5, label="型を決める（ガンマ分布）")
        ax.plot(grid[:k], curve[:k], color=ds.BLUE, lw=3, ls="--", label="型を決めない（カーネル密度推定）")
        ax.legend(frameon=False, fontsize=16)

    def test(fig, p):
        ax = fig.add_axes([.36, .25, .56, .55])
        fold, score = np.arange(500) % 5, {}
        for name, way in (("正規分布", lambda a, b: FAMILIES["normal"].log(b, FAMILIES["normal"].estimate(a))),
                          ("カーネル密度推定", lambda a, b: kernel_log(b, a, choose_width(a, rng, 0.0)[0], 0.0)), ("ガンマ分布", lambda a, b: fam.log(b, fam.estimate(a)))):
            score[name] = scores.setdefault(name, np.mean([way(x[fold != k], x[fold == k]).mean() for k in range(5)]))
        v = np.array(list(score.values()))
        low = v.min() - .05
        ax.barh(range(3), (v - low) * ease(p), color=["#c9c9c9", ds.BLUE, ds.ORANGE], height=.55)
        ax.set_yticks(range(3), list(score))
        ax.grid(False)
        ax.set(xticks=[], xlim=(0, (v.max() - low) * 1.25), xlabel="使わなかったデータの言い当てやすさ（右ほど良い）")
        for i, s in enumerate(v):
            if p == 1:
                ax.text(s - low + .003, i, f"{s:.3f}", va="center", fontsize=18)
    scores = {}

    def area(fig, p):
        ax = frame(fig)
        ax.plot(grid, formula, color=ds.ORANGE, lw=3.5)
        reach = inside & (grid <= 1000 + 2000 * ease(p))
        ax.fill_between(grid[reach], formula[reach], color=ds.ORANGE, alpha=.35)
        if p == 1:
            ax.text(2000, 1.3e-4, f"面積 {share:.0%}", ha="center", fontsize=26)
        ax.set_xticks([0, 1000, 3000, 5000, 7000])

    m = Movie(path)
    m.scene("1. ヒストグラムは、箱の幅で見え方が変わる", "500回の購入額です。幅が広いと形がつぶれ、狭いと偶然のでこぼこだらけになります。", boxes, 6, 2)
    m.scene("2. 出やすさを、1本の曲線で表す", "式の決まった分布を当てはめる方法と、型を決めずにデータから曲線を作る方法があります。\n正規分布は、このデータの左右非対称な形に合いません。", lines, 4, 5, poster=True)
    m.scene("3. 使わなかったデータで、よい方法を選ぶ", "データの一部を隠して曲線を作り、隠した値をどれだけ言い当てるかを比べます。\n見た目ではなく、この点数で選びます。", test, 2, 5)
    m.scene("4. 面積が、確率になる", f"曲線の下の面積は、全体で1です。1,000円〜3,000円の部分の面積が、\nその範囲に入る確率（{share:.0%}）になります。高さそのものは、確率ではありません。", area, 3, 5)
    return m.close()


if __name__ == "__main__":
    build({"density": density}, Path(__file__).resolve().parents[1] / "assets")
