"""尖度の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

BOX = [0.08, 0.25, 0.86, 0.57]


def tails(path):
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(4)
    n = 1000
    data = {"極端な値が出にくい": rng.uniform(-1, 1, n), "正規分布": rng.normal(size=n), "極端な値が出やすい": rng.standard_t(4, n)}
    data = {k: (v - v.mean()) / v.std() for k, v in data.items()}
    value = {k: float(stats.kurtosis(v, bias=False)) for k, v in data.items()}
    names = list(data)
    heavy = data[names[2]]

    height = rng.uniform(.1, .5, n)
    height[abs(heavy).argmax()] = .3

    def dots(fig, p):
        for i, (k, v) in enumerate(data.items()):
            ax = fig.add_axes([.08 + .3 * i, .25, .26, .53])
            c = max(2, int(n * ease(p)))
            ax.scatter(range(c), v[:c], s=9, color=np.where(abs(v[:c]) > 3, ds.ORANGE, ds.BLUE), alpha=.7, lw=0)
            ax.axhspan(-3, 3, color=ds.PALE, alpha=.35, lw=0)
            ax.set(ylim=(-9, 9), xticks=[], xlim=(0, n))
            ax.set_title(k, fontsize=16, loc="left")
            if i:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel("標準偏差の何倍か")

    def power(fig, p):
        ax = fig.add_axes(BOX)
        z = np.linspace(-3.2, 3.2, 200)
        k = max(2, int(200 * ease(p)))
        ax.plot(z[:k], z[:k] ** 2, color="#9a9a9a", lw=3)
        ax.plot(z[:k], z[:k] ** 4, color=ds.ORANGE, lw=3)
        if p == 1:
            ax.text(-2.7, 14, "2乗（分散）", color="#707070", fontsize=17, ha="center")
            ax.text(2.55, 68, "4乗（尖度）", color=ds.ORANGE, fontsize=17, ha="right")
            for q in (1, 2, 3):
                ax.scatter([q], [q ** 4], color=ds.ORANGE, s=70, zorder=3)
                ax.text(q - .1, q ** 4 + 3, f"{q}倍 → {q ** 4}", ha="right", fontsize=15)
        ax.set(xlabel="平均から、標準偏差の何倍離れているか", ylabel="尖度への効き方", ylim=(0, 105), xlim=(-3.3, 3.3))

    def score(fig, p):
        ax = fig.add_axes([.27, .25, .66, .55])
        t = ease(p)
        v = np.array([value[k] for k in names])
        ax.barh(range(3), v * t, color=["#9a9a9a", "#9a9a9a", ds.ORANGE], height=.55)
        ax.axvline(0, color=ds.INK, lw=1.5)
        ax.set_yticks(range(3), names)
        ax.grid(axis="y", visible=False)
        for i, q in enumerate(v):
            if t == 1:
                ax.text(max(q, 0) + .12, i, f"{q:+.1f}", va="center", fontsize=19)
        ax.set(xlabel="尖度（正規分布を0とする）", xlim=(-2, v.max() * 1.2), ylim=(-.6, 2.6))

    def single(fig, p):
        ax = fig.add_axes(BOX)
        keep = np.delete(heavy, abs(heavy).argmax())
        a, b = value[names[2]], float(stats.kurtosis(keep, bias=False))
        x = heavy[abs(heavy).argmax()]
        ax.scatter(heavy, height, s=12, color=ds.BLUE, alpha=.5, lw=0)
        ax.scatter([x], [.3], s=260, facecolor="none", edgecolor=ds.ORANGE, lw=3)
        ax.text(0, .78, f"全{n:,}件の尖度 {a:.1f}" + (f"　→　この1件を除くと {b:.1f}" if p == 1 else ""), ha="center", fontsize=20)
        ax.set(ylim=(0, 1), yticks=[], xlabel="平均から、標準偏差の何倍離れているか", xlim=(-abs(x) - 1, abs(x) + 1))

    m = Movie(path)
    m.scene("1. ばらつきは同じでも、外れ方が違う", "3つとも標準偏差は同じです。オレンジは、標準偏差の3倍より離れた極端な値です。\n右のデータでは、極端な値がときどき大きく飛び出します。", dots, 3, 5, poster=True)
    m.scene("2. 差を4乗すると、極端な値だけが目立つ", "平均の近くの値はほとんど効かず、遠くの値が大きく効きます。\n尖度は、この4乗の平均を、標準偏差の4乗で割った数です。", power, 3, 5)
    m.scene("3. 正規分布を0として比べる", "プラスなら極端な値が出やすく、マイナスなら出にくい分布です。\n「山のとがり具合」ではなく、「裾の重さ」を表す数です。", score, 2, 5)
    m.scene("4. たった1件で、大きく変わる", "4乗するため、入力ミスが1件あるだけで値が跳ね上がります。\n最も離れた値を除いたときの尖度も、必ず一緒に見ます。", single, 1.5, 5)
    return m.close()


if __name__ == "__main__":
    build({"tails": tails}, Path(__file__).resolve().parents[1] / "assets")
