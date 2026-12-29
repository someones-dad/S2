"""標本分散の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

BOX = [0.08, 0.25, 0.86, 0.57]


def squares(path):
    import numpy as np

    x = np.array([3., 5, 6, 8, 13])
    mean, gap = x.mean(), x - x.mean()
    v = float((gap ** 2).mean())
    rng = np.random.default_rng(2)
    calm, wild = rng.normal(30, 2, 60), rng.normal(30, 7, 60)

    def line(fig, p, t2=0.0):
        ax = fig.add_axes(BOX)
        t = ease(p)
        for i, (a, g) in enumerate(zip(x, gap)):
            ax.plot([mean, mean + g * t], [i, i], color=ds.ORANGE, lw=6, solid_capstyle="butt")
            ax.scatter([a], [i], s=260, color=ds.BLUE, zorder=3)
            if t == 1:
                ax.text(a + (.5 if g > 0 else -.5), i, f"{g:+.0f}", va="center", ha="left" if g > 0 else "right", fontsize=20)
        ax.axvline(mean, color=ds.INK, lw=2, ls="--")
        ax.text(mean - .2, 4.6, f"平均 {mean:.0f}分", ha="right", fontsize=17)
        ax.set(xlim=(0, 16), ylim=(-.6, 5.1), xlabel="対応時間（分）", yticks=[])

    def area(fig, p):
        ax = fig.add_axes(BOX)
        left = 0
        for i, g in enumerate(gap):
            t, side = part(p, i * .16, i * .16 + .3), abs(g)
            if side:
                ax.add_patch(ds_rect((left, 0), side * t, side * t, ds.ORANGE, .55))
                if t == 1:
                    ax.text(left + side / 2, side / 2, f"{side:.0f}×{side:.0f}\n={g ** 2:.0f}" if side > 1.5 else f"{g ** 2:.0f}", ha="center", va="center", fontsize=17)
            else:
                ax.text(left + .4, .4, "0", fontsize=17, ha="center")
            left += max(side, .8) + .8
        ax.set(xlim=(-.3, 17), ylim=(0, 7.2))
        ax.set_aspect("equal", anchor="W")
        ax.axis("off")

    def level(fig, p):
        ax = fig.add_axes(BOX)
        side, t = v ** .5, ease(p)
        for i, g in enumerate(gap):
            now = abs(g) + (side - abs(g)) * t
            ax.add_patch(ds_rect((i * 4.2, 0), now, now, ds.BLUE if t == 1 else ds.ORANGE, .55))
            if t == 1:
                ax.text(i * 4.2 + side / 2, side / 2, f"{v:.1f}", ha="center", va="center", fontsize=20)
        if t == 1:
            ax.annotate("", (0, side + .4), (side, side + .4), arrowprops={"arrowstyle": "<->", "lw": 2})
            ax.text(side / 2, side + .7, f"1辺 {side:.2f}分（標準偏差）", fontsize=18, ha="left")
        ax.set(xlim=(-.3, 21), ylim=(0, 6.6))
        ax.set_aspect("equal", anchor="W")
        ax.axis("off")

    def compare(fig, p):
        for k, (d, name) in enumerate(((calm, "担当A"), (wild, "担当B"))):
            ax = fig.add_axes([.08 + .46 * k, .25, .4, .53])
            n = max(2, int(60 * ease(p)))
            ax.scatter(range(n), d[:n], s=30, color=ds.BLUE, alpha=.7, lw=0)
            ax.axhline(d.mean(), color=ds.INK, ls="--", lw=1.5)
            ax.axhspan(d.mean() - d.std(), d.mean() + d.std(), color=ds.ORANGE, alpha=.18)
            ax.set(ylim=(8, 52), xlim=(-2, 61), xticks=[], ylabel="対応時間（分）" if k == 0 else "")
            ax.set_title(f"{name}  平均{d.mean():.0f}分  標準偏差{d.std():.1f}分", loc="left", fontsize=17)

    m = Movie(path)
    m.scene("1. 平均からの差（偏差）を測る", "5件の対応時間です。差をそのまま足すと、プラスとマイナスが打ち消し合って0になります。", line, 2.5, 4)
    m.scene("2. 差を2乗して、打ち消し合わないようにする", "2乗は、1辺が差の長さの正方形の面積です。離れた値ほど、面積は急に大きくなります。", area, 4, 4)
    m.scene("3. 面積をならした大きさが、標本分散", f"（25＋9＋4＋1＋… のような）面積の合計を、件数5で割ります。ここでは{v:.1f}です。\n1辺の長さに戻したものが標準偏差で、単位は元の「分」になります。".replace("（25＋9＋4＋1＋… のような）", f"{'＋'.join(f'{g ** 2:.0f}' for g in gap)}という"), level, 3, 5, poster=True)
    m.scene("4. 平均が同じでも、ばらつきは違う", "2人とも平均は約30分です。Bは日によって大きく変わるので、約束の時間を決めにくくなります。", compare, 3, 4.5)
    return m.close()


def ds_rect(at, w, h, color, alpha):
    from matplotlib.patches import Rectangle
    return Rectangle(at, w, h, color=color, alpha=alpha, lw=0)


if __name__ == "__main__":
    build({"squares": squares}, Path(__file__).resolve().parents[1] / "assets")
