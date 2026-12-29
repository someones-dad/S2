"""尤度の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

BOX = [0.08, 0.25, 0.86, 0.57]


def compare(path):
    import numpy as np
    from scipy import stats

    k, n = 8, 10
    grid = np.linspace(.001, .999, 500)
    like = stats.binom.pmf(k, n, grid)
    kinds = [(.5, "#8a8a8a"), (.8, ds.BLUE)]

    def coins(fig, p):
        ax = fig.add_axes(BOX)
        seq = [1, 1, 0, 1, 1, 1, 0, 1, 1, 1]
        for i in range(int(10 * ease(p) + 1e-9)):
            ax.scatter([i], [0], s=2600, color=ds.BLUE if seq[i] else "#cfcfcf", lw=0)
            ax.text(i, 0, "成功" if seq[i] else "失敗", ha="center", va="center", color="white" if seq[i] else ds.INK, fontsize=16)
        ax.set(xlim=(-.7, 9.7), ylim=(-1, 1))
        ax.axis("off")

    def two(fig, p):
        for i, (q, color) in enumerate(kinds):
            ax = fig.add_axes([.08 + .46 * i, .25, .4, .53])
            v = stats.binom.pmf(range(11), n, q)
            t = part(p, i * .4, .5 + i * .4)
            bars = ax.bar(range(11), v * t, color="#dddddd")
            bars[k].set_color(color)
            if t == 1:
                ax.text(k, v[k] + .008, f"{v[k]:.3f}", ha="center", fontsize=20, color=color)
            ax.set(ylim=(0, .35), xticks=range(0, 11, 2), xlabel="10回のうちの成功回数", yticks=[])
            ax.set_title(f"仮説: 成功率{q:.0%}", loc="left", fontsize=18)

    def curve(fig, p, mark=False):
        ax = fig.add_axes(BOX)
        c = max(2, int(500 * ease(p)))
        ax.plot(grid[:c], like[:c], color=ds.BLUE, lw=4)
        for q, color in kinds:
            if grid[c - 1] >= q:
                v = stats.binom.pmf(k, n, q)
                ax.plot([q, q], [0, v], color=color, lw=2, ls="--")
                ax.scatter([q], [v], color=color, s=130, zorder=4)
                ax.text(q - .015, v + .012, f"{q:.0%}の尤度 {v:.3f}", ha="right", fontsize=17, color=color)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set(xlim=(0, 1), ylim=(0, .36), xlabel="仮定した成功率", ylabel="尤度")

    def more(fig, p):
        ax = fig.add_axes(BOX)
        for i, (m, color) in enumerate(((10, "#b9b9b9"), (50, "#84b9f3"), (250, ds.BLUE))):
            if p > i / 3:
                v = stats.binom.logpmf(round(.8 * m), m, grid)
                ax.plot(grid, np.exp(v - v.max()), color=color, lw=3.5, label=f"{m}回のうち{round(.8 * m)}回成功")
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set(xlim=(.2, 1), ylim=(0, 1.08), xlabel="仮定した成功率", ylabel="尤度（最大を1とした比）")
        ax.legend(frameon=False, fontsize=16, loc="upper left")

    ratio = stats.binom.pmf(k, n, .8) / stats.binom.pmf(k, n, .5)
    m = Movie(path)
    m.scene("1. 10回のうち、8回成功した", "このデータは、本当の成功率が何%のときに起きやすいでしょうか。", coins, 3, 3)
    m.scene("2. 仮説ごとに、8回成功する確率を計算する", f"成功率50%なら0.044、80%なら0.302です。80%と考えるほうが、\nこのデータは{ratio:.1f}倍起きやすくなります。この「起きやすさ」が尤度です。", two, 4, 5.5)
    m.scene("3. 全ての成功率で計算すると、山ができる", "データは固定して、仮説のほうを動かした曲線です。\n頂上は80%で、データの割合と一致します。", curve, 4, 5, poster=True)
    m.scene("4. データが増えると、山は細くなる", "割合は同じ8割でも、回数が多いほど、合わない仮説の尤度が急に小さくなります。\n候補を、よりはっきり絞り込めます。", more, 3, 5)
    return m.close()


if __name__ == "__main__":
    build({"compare": compare}, Path(__file__).resolve().parents[1] / "assets")
