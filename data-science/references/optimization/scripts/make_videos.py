"""数理最適化の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py          （全て）
    python make_videos.py region    （1本だけ）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

import numpy as np  # noqa: E402

LEFT, RIGHT, WIDE = [0.07, 0.24, 0.40, 0.58], [0.56, 0.24, 0.40, 0.58], [0.07, 0.24, 0.89, 0.58]

# 製品A・Bを作る。利益はAが4、Bが5。機械と材料に限りがある。
GAIN = np.array([4., 5.])
LIMITS = [("機械の時間", np.array([2., 3.]), 24.), ("材料", np.array([3., 1.5]), 22.)]
SHADE = "#cfe2fa"


def best(limits, integer=False):
    from scipy.optimize import LinearConstraint, milp

    A = np.array([a for _, a, _ in limits])
    return milp(-GAIN, integrality=[int(integer)] * 2, constraints=LinearConstraint(A, -np.inf, [b for *_, b in limits])).x


def corners(limits):
    """作れる範囲の角。全ての境界線の交点から、条件を守るものだけを残す。"""
    lines = [*((a, b) for _, a, b in limits), (np.array([1., 0]), 0.), (np.array([0, 1.]), 0.)]
    found = []
    for i, (a, b) in enumerate(lines):
        for c, d in lines[i + 1:]:
            if abs(np.linalg.det([a, c])) > 1e-9:
                q = np.linalg.solve([a, c], [b, d])
                if (q >= -1e-9).all() and all(e @ q <= f + 1e-9 for _, e, f in limits):
                    found.append(q)
    found = np.array(found)
    middle = found.mean(0)
    return found[np.argsort(np.arctan2(*(found - middle).T[::-1]))]


def plane(fig, limits, shown=9, spot=WIDE, fill=1.0):
    ax = fig.add_axes(spot)
    ax.set(xlim=(0, 11), ylim=(0, 9), xlabel="製品Aを作る数", ylabel="製品Bを作る数")
    x = np.array([0, 12.])
    for k, (name, a, b) in enumerate(limits[:shown]):
        ax.plot(x, (b - a[0] * x) / a[1], color=ds.INK, lw=2, ls="-" if k == 0 else "--", label=f"{name}の上限")
    if shown:
        ax.fill(*corners(limits[:shown]).T, color=SHADE, alpha=fill, lw=0, zorder=0)
        ax.legend(loc="upper right", frameon=False, fontsize=16)
    return ax


def isoline(ax, value, color=ds.ORANGE):
    x = np.array([0, 12.])
    ax.plot(x, (value - GAIN[0] * x) / GAIN[1], color=color, lw=4)


def region(path):
    top = best(LIMITS)
    goal = float(GAIN @ top)
    more = [LIMITS[0], ("材料", LIMITS[1][1], 27.)]
    top2 = best(more)

    def one(fig, p):
        ax = plane(fig, LIMITS, 0)
        g = np.array([(a, b) for a in range(0, 11) for b in range(0, 9)])
        ax.scatter(*g[:max(1, int(ease(p) * len(g)))].T, s=55, color="#a8a8a8", lw=0)

    def two(fig, p):
        plane(fig, LIMITS, 1 if p < .5 else 2, fill=part(p, 0, .35) if p < .5 else part(p, .5, .85))

    def three(fig, p):
        ax = plane(fig, LIMITS)
        value = goal * (.25 + .75 * ease(p))
        isoline(ax, value)
        fig.text(.95, .925, f"利益 {value:.1f}", ha="right", va="center", fontsize=22, color=ds.ORANGE)
        if p >= 1:
            ax.scatter(*top, s=190, color=ds.ORANGE, zorder=5)

    def four(fig, p):
        now = [LIMITS[0], ("材料", LIMITS[1][1], 22 + 5 * ease(p))]
        ax = plane(fig, now)
        spot = best(now)
        isoline(ax, GAIN @ spot)
        ax.scatter(*spot, s=190, color=ds.ORANGE, zorder=5)
        fig.text(.95, .925, f"材料 {now[1][2]:.0f}  利益 {GAIN @ spot:.1f}", ha="right", va="center", fontsize=22, color=ds.ORANGE)

    m = Movie(path)
    m.scene("1. 何をいくつ作ると、利益が最大か", "製品Aは1個で利益4、Bは5です。横がAの数、縦がBの数で、点の1つ1つが作り方の候補です。", one, 2.5, 3.5)
    m.scene("2. 制約が、選べる範囲を切り取る", "機械の時間と材料には限りがあります。線より上は作れません。\n両方を守れるのは、青い範囲の中だけです。", two, 4, 3.5)
    m.scene("3. 利益の線を、ぎりぎりまで押し上げる", "オレンジの線の上は、どこでも利益が同じです。\n範囲に触れたまま最も遠くまで動かすと、角で止まります。そこが最も良い作り方です。", three, 4, 4.5, poster=True)
    m.scene("4. 制約をゆるめる価値も分かる", f"材料を22から27に増やすと、利益は{goal:.1f}から{GAIN @ top2:.1f}に増えます。\nどの制約を見直すと得かを、解き直して確かめられます。", four, 3.5, 4.5)
    return m.close()


def integer(path):
    limits = [("機械の時間", np.array([3., 4.]), 22.), ("材料", np.array([4., 1.]), 21.)]
    smooth, whole = best(limits), best(limits, True)
    down, near = np.floor(smooth), np.round(smooth)
    inside = np.array([(a, b) for a in range(11) for b in range(9) if all(c @ [a, b] <= d for _, c, d in limits)])
    assert GAIN @ whole > GAIN @ down and max(GAIN @ inside.T) == GAIN @ whole

    def draw(points, title=None):
        def inner(fig, p):
            ax = plane(fig, limits)
            ax.scatter(*inside.T, s=55, color="#8f8f8f", lw=0, zorder=2)
            for k, (q, color, text, shift) in enumerate(points):
                if p >= (k + 1) / len(points) - .3:
                    ax.scatter(*q, s=200, color=color, zorder=5 + k)
                    ax.annotate(text, q, xytext=shift, textcoords="offset points", fontsize=17, va="center",
                                arrowprops=dict(arrowstyle="-", color=color, lw=1.2) if shift[0] > 100 else None,
                                bbox=dict(fc="#fcfcfc", ec="none", alpha=.85, pad=2), zorder=9)
        return inner
    a = (smooth, ds.ORANGE, f"小数でよければ ({smooth[0]:.2f}, {smooth[1]:.2f})  利益 {GAIN @ smooth:.1f}", (16, 14))
    b = (down, "#5a5a5a", f"切り捨て ({down[0]:.0f}, {down[1]:.0f})  利益 {GAIN @ down:.0f}", (290, 6))
    c = (whole, ds.BLUE, f"整数で最も良い ({whole[0]:.0f}, {whole[1]:.0f})  利益 {GAIN @ whole:.0f}", (16, 14))

    def split(fig, p):
        cut = int(np.floor(smooth[0]))
        ax = plane(fig, limits)
        ax.axvspan(cut, cut + 1, color="#fcfcfc", zorder=1)
        ax.axvspan(cut, cut + 1, color="#f3c9ad", alpha=.55 * ease(p), zorder=1, lw=0)
        ax.scatter(*inside.T, s=55, color="#8f8f8f", lw=0, zorder=2)
        ax.scatter(*smooth, s=200, color=ds.ORANGE, zorder=5)
        for lower, text, x in ((True, f"Aは{cut}個以下", cut - .15), (False, f"Aは{cut + 1}個以上", cut + 1.15)):
            extra = [*limits, ("", np.array([1., 0]) if lower else np.array([-1., 0]), float(cut) if lower else -float(cut + 1))]
            q = best(extra)
            if p > .6:
                ax.scatter(*q, s=170, color=ds.BLUE, zorder=6)
                ax.text(2.6 if lower else x, 7.4 if lower else 5.2, f"{text}\n最大 {GAIN @ q:.1f}", ha="right" if lower else "left", va="center", fontsize=17)

    m = Movie(path)
    m.scene(f"1. 「{smooth[0]:.2f}個」は、作れない", "選べるのは、整数の点だけです。ところが、範囲の角はちょうど整数になるとは限りません。", draw([a]), 2, 4)
    m.scene("2. 切り捨てると、損をすることがある", "角の値を切り捨てれば制約は守れますが、もっと良い点を見逃すことがあります。\n四捨五入では、制約を破ることもあります。", draw([a, b]), 2, 4)
    m.scene("3. 範囲を分けて、調べる場所を減らす", "小数の答えを挟んで「以下」と「以上」に分け、それぞれを解きます。\n小数を許した最大値が、すでに見つけた整数の答えに届かない側は、もう調べなくて済みます。", split, 3, 6)
    m.scene("4. 整数のなかで、最も良い答え", "分けて調べることを繰り返し、これより良い整数の点がないことまで確かめます。\n「選ぶ・選ばない」の問題も、0か1の整数として同じように解きます。", draw([a, b, c]), 2, 5, poster=True)
    return m.close()


if __name__ == "__main__":
    build({"region": region, "integer": integer}, Path(__file__).resolve().parents[1] / "assets")
