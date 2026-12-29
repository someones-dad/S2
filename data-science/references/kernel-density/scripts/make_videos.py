"""カーネル密度推定の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

BOX = [0.08, 0.25, 0.86, 0.57]


def kernels(path):
    import numpy as np
    from distributions import choose_width, kernel_log

    rng = np.random.default_rng(9)
    few = np.array([11.2, 11.8, 12.1, 12.4, 13.3, 17.6, 18.2, 18.7])
    grid = np.linspace(8, 23, 500)
    hill = lambda c, h: np.exp(-.5 * ((grid - c) / h) ** 2) / (h * np.sqrt(2 * np.pi) * len(few))  # noqa: E731
    x = np.concatenate([rng.normal(12.2, .8, 160), rng.normal(18.6, 1.1, 140)])
    best, widths, score = choose_width(x, rng)
    path_h = np.geomspace(widths[0], widths[-1] * 1.6, 200)

    def frame(fig, box=BOX):
        ax = fig.add_axes(box)
        ax.set(xlim=(8, 23), yticks=[], xlabel="来店時刻（時）", xticks=range(8, 24, 2))
        return ax

    def pile(fig, p):
        ax = frame(fig)
        k = min(8, int(8 * p + 1e-9))
        total = np.zeros(500)
        for c in few[:k]:
            ax.plot(grid, hill(c, .7), color=ds.ORANGE, lw=2)
            total += hill(c, .7)
        ax.scatter(few, np.full(8, .003), s=110, color=ds.INK, zorder=4)
        if k:
            ax.plot(grid, total, color=ds.BLUE, lw=4)
        ax.set_ylim(0, .3)

    def width(fig, p):
        h = path_h[int(199 * p / .72)] if p < .72 else float(np.exp(np.log(path_h[-1]) + np.log(best / path_h[-1]) * part(p, .75, 1)))
        ax = frame(fig, [.06, .25, .5, .55])
        ax.hist(x, np.arange(8, 23.1, .5), density=True, color="#e4e4e4", edgecolor="white")
        ax.plot(grid, np.exp(kernel_log(grid, x, h)), color=ds.BLUE, lw=3.5)
        ax.set_ylim(0, .36)
        bx = fig.add_axes([.65, .25, .3, .55])
        bx.plot(widths, score, color="#c9c9c9", lw=3)
        now = np.interp(h, widths, score)
        bx.scatter([min(h, widths[-1])], [now], s=130, color=ds.BLUE, zorder=3)
        bx.scatter([best], [score.max()], s=420, facecolor="none", edgecolor=ds.ORANGE, lw=3)
        bx.set(xscale="log", yticks=[], xlabel="山の幅（帯域幅）", ylabel="隠した1件の言い当てやすさ", ylim=(score.min() - .05, score.max() + .08))
        bx.set_xticks([.2, .5, 1, 2], ["0.2", "0.5", "1", "2"])
        bx.minorticks_off()

    def done(fig, p):
        ax = frame(fig)
        d = np.exp(kernel_log(grid, x, best))
        ax.hist(x, np.arange(8, 23.1, .5), density=True, color="#e4e4e4", edgecolor="white")
        ax.plot(grid, d, color=ds.BLUE, lw=4)
        for low, high, name in ((8, 15, "昼の山"), (15, 23, "夕方の山")):
            i = np.where((grid > low) & (grid < high), d, 0).argmax()
            ax.annotate(f"{name} {grid[i]:.1f}時", (grid[i], d[i]), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=19, color=ds.BLUE)
        ax.axvline(x.mean(), color=ds.ORANGE, ls="--", lw=2.5, ymax=.75)
        ax.text(x.mean(), .245, f"平均 {x.mean():.1f}時", ha="center", color=ds.ORANGE, fontsize=17)
        ax.set_ylim(0, .32)

    m = Movie(path)
    m.scene("1. 1件ごとに、小さな山を置いて足す", "黒い点が8人の来店時刻です。1人ずつ小さな山（オレンジ）を置き、全部を足した曲線（青）が\n分布の推定です。人が集まる時刻ほど、山が重なって高くなります。", pile, 6, 4)
    m.scene("2. 山の幅を変えると、見え方が変わる", "狭いと偶然のでこぼこを拾い、広いと2つの山が1つにつぶれます。\n1件を隠して残りから言い当てる計算を繰り返し、最もよく当たる幅（オレンジの丸）を選びます。", width, 7, 4.5)
    m.scene("3. 平均だけでは見えない、2つの山が分かる", "平均の時刻は、実は人の少ない時間帯です。昼と夕方で客層が違うかもしれないので、\n分けて調べる手がかりになります。", done, .1, 6, poster=True)
    return m.close()


if __name__ == "__main__":
    build({"kernels": kernels}, Path(__file__).resolve().parents[1] / "assets")
