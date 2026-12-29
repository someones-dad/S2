"""HDBSCANの解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py          （全て）
    python make_videos.py density    （1本だけ）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

import numpy as np  # noqa: E402

LEFT, RIGHT, MIDDLE = [0.07, 0.24, 0.40, 0.58], [0.56, 0.24, 0.40, 0.58], [0.25, 0.20, 0.50, 0.65]

COLORS, MARKERS = [ds.BLUE, ds.ORANGE, ds.AQUA], ["o", "s", "^"]


def town(seed=80):
    """細長いまとまり、丸いまとまり、小さく濃いまとまりと、まばらな点。"""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 110)
    band = np.c_[1.2 + 5.6 * t, 7 + 1.4 * np.sin(t * 5.5)] + rng.normal(0, .17, (110, 2))
    ball = rng.normal([7.9, 2.4], .5, (70, 2))
    small = rng.normal([2.4, 2.2], .22, (40, 2))
    return np.vstack([band, ball, small, rng.uniform(0.3, 9.7, (16, 2))])


def linked(X, reach, limit):
    """距離がlimit以下の点どうしをつないだときの、つながりの番号と線。"""
    from scipy.sparse.csgraph import connected_components
    return connected_components(reach <= limit)[1]


def reachability(X, k=5):
    from scipy.spatial.distance import cdist
    d = cdist(X, X)
    core = np.sort(d, axis=1)[:, k - 1]
    return np.maximum(d, np.maximum(core[:, None], core[None])), core


def paint(ax, X, label, size=34):
    ax.scatter(*X[label < 0].T, s=size, color=ds.INK, marker="x", lw=1.8)
    for c in range(int(label.max()) + 1):
        ax.scatter(*X[label == c].T, s=size, color=COLORS[c % 3], marker=MARKERS[c % 3], alpha=.85, lw=0)
    ax.set(xlim=(0, 10), ylim=(0, 10), xticks=[], yticks=[])


def density(path):
    from scipy.sparse.csgraph import minimum_spanning_tree
    from sklearn.cluster import HDBSCAN

    X = town()
    reach, core = reachability(X)
    tree = minimum_spanning_tree(reach).tocoo()
    final = HDBSCAN(min_cluster_size=12, min_samples=5, copy=True).fit(X).labels_
    final = np.where(final < 0, -1, np.argsort(np.argsort(-np.bincount(final[final >= 0])))[final])
    assert final.max() == 2
    limits, floor = np.linspace(.12, 2.0, 95), 12

    def big(limit):
        part_of = linked(X, reach, limit)
        size = np.bincount(part_of)
        return part_of, [c for c in np.argsort(-size) if size[c] >= floor]
    counts = [len(big(v)[1]) for v in limits]
    three = [v for v, c in zip(limits, counts) if c == 3 and v > limits[max(i for i, k in enumerate(counts) if k > 3)]]
    assert counts.count(3) > 1.3 * max(counts.count(c) for c in set(counts) - {0, 3})  # 「長く続く」が図と合うこと
    assert counts[-1] == 1

    def raw(fig, p):
        ax = fig.add_axes(MIDDLE)
        ax.scatter(*X.T, s=34, color=ds.SUB, alpha=.7, lw=0)
        ax.set(xlim=(0, 10), ylim=(0, 10), xticks=[], yticks=[])

    def circles(fig, p):
        from matplotlib.patches import Circle
        raw(fig, p)
        ax = fig.axes[0]
        ax.set_position([0.31, 0.20, 0.3656, 0.65])  # 円がつぶれないように正方形にする
        dense = int(np.argmin(np.where(X[:, 1] < 4, core, 9)))
        fits = (X - core[:, None] > 0).all(1) & (X + core[:, None] < 10).all(1)  # 円が枠に収まる点から選ぶ
        sparse = int(np.argmax(np.where(fits, core, 0)))
        for i, color in ((dense, ds.BLUE), (sparse, ds.ORANGE)):
            ax.add_patch(Circle(X[i], max(core[i] * ease(p), .01), fc=color, alpha=.22, ec=color, lw=2.5))
            ax.scatter(*X[i], s=110, color=color, zorder=5)
        if p >= 1:
            for i, word in ((dense, "混んでいる"), (sparse, "まばら")):
                fig.text(0.70, 0.62 if i == dense else 0.44, f"{word}\n半径 {core[i]:.2f}", fontsize=20, linespacing=1.5, va="center",
                         color=ds.INK, bbox=dict(boxstyle="square,pad=0.3", fc="#dcebfd" if i == dense else "#fde4d7", ec="none"))

    def sweep(fig, p):
        i = int(ease(p) * (len(limits) - 1))
        ax = fig.add_axes(LEFT)
        part_of, keep = big(limits[i])
        for a, b, w in zip(tree.row, tree.col, tree.data):
            if w <= limits[i]:
                ax.plot(X[[a, b], 0], X[[a, b], 1], color=ds.BLUE, lw=2, alpha=.7, zorder=1)
        inside = np.isin(part_of, keep)
        ax.scatter(*X[inside].T, s=30, color=ds.BLUE, lw=0)
        ax.scatter(*X[~inside].T, s=26, color="#a8a8a8", lw=0)
        ax.set(xlim=(0, 10), ylim=(0, 10), xticks=[], yticks=[])
        ax.set_title(f"つなぐ距離 {limits[i]:.2f}", loc="left", fontsize=16, color=ds.SUB)
        steps(fig, i)

    def steps(fig, i, mark=False):
        ax = fig.add_axes(RIGHT)
        ax.step(limits[:i + 1], counts[:i + 1], where="post", color=ds.BLUE, lw=3)
        ax.set(xlim=(0, 2.05), ylim=(0, max(counts) + 1), xlabel="つなぐ距離", yticks=range(max(counts) + 1))
        ax.set_title(f"{floor}点以上のまとまりの数", loc="left", fontsize=16, color=ds.SUB)
        if mark:
            ax.axvspan(min(three), max(three), color=ds.PALE, lw=0, zorder=0)
            ax.text((min(three) + max(three)) / 2, 3.15, "3つの状態が長く続く", ha="center", va="bottom", fontsize=16)

    def result(fig, p):
        ax = fig.add_axes(LEFT)
        paint(ax, X, final)
        ax.set_title("3つのグループと、外れ値（×）", loc="left", fontsize=16, color=ds.SUB)
        steps(fig, len(limits) - 1, True)

    m = Movie(path)
    m.scene("1. 形も大きさも違うまとまりがある", "人の目には、細長い帯、丸いかたまり、小さく濃いかたまりと、まばらな点が見えます。", raw, 0.1, 4)
    m.scene("2. まわりの混み具合を測る", "それぞれの点から円を広げ、自分を含めて5点が入るまでの半径を測ります。\n半径が小さいほど、混んでいる場所です。", circles, 3, 4)
    m.scene("3. 近い点から順につないでいく", "まばらな点は、遠くにあるものとして扱います。つなぐ距離を広げると、\n濃い場所からまとまりが現れ、やがてほとんどが1つにつながります。", sweep, 9, 2)
    m.scene("4. 長く残ったまとまりを、グループとする", "距離を変えても残り続けるまとまりは、本物らしいと考えます。グループの数を先に決める必要がなく、\n最後まで入らなかった点は外れ値になります。", result, 0.1, 6.5, poster=True)
    return m.close()


def compare(path):
    from sklearn.cluster import HDBSCAN, KMeans
    from sklearn.datasets import make_moons

    rng = np.random.default_rng(1)
    moons = np.vstack([make_moons(400, noise=.05, random_state=0)[0], rng.uniform([-1.6, -1.2], [2.6, 1.7], (16, 2))])
    K = KMeans(2, n_init=10, random_state=0).fit(moons).labels_
    H = HDBSCAN(min_cluster_size=15, min_samples=5, copy=True).fit(moons).labels_
    assert H.max() == 1 and (H < 0).sum() >= 8
    smooth = rng.normal(0, 1, (300, 2))
    S = HDBSCAN(min_cluster_size=30, min_samples=10, copy=True).fit(smooth).labels_
    near = np.vstack([rng.normal([-1.45, 0], .8, (150, 2)), rng.normal([1.45, 0], .8, (150, 2))])
    N = HDBSCAN(min_cluster_size=15, min_samples=7, copy=True).fit(near).labels_
    left_out = (N < 0).mean()
    assert S.max() < 0 and N.max() == 1 and left_out > .15

    def panel(fig, X, label, box, title):
        ax = fig.add_axes(box)
        if label is None:
            ax.scatter(*X.T, s=34, color=ds.SUB, alpha=.7, lw=0)
        else:
            paint(ax, X, label)
        low, high = X.min(0), X.max(0)
        ax.set(xlim=(low[0] - .25, high[0] + .25), ylim=(low[1] - .25, high[1] + .25), xticks=[], yticks=[])
        ax.set_title(title, loc="left", fontsize=16, color=ds.SUB)

    m = Movie(path)
    m.scene("1. k-meansは、丸く分ける", "中心からの近さで分けるため、三日月を途中で切ってしまいます。\n離れた点も、必ずどちらかに入れます。",
            lambda f, p: (panel(f, moons, None, LEFT, "元のデータ"), panel(f, moons, K, RIGHT, "k-means")), 0.1, 5)
    m.scene("2. HDBSCANは、つながりをたどって分ける", "混んでいる場所をたどるので、曲がった形もそのまま1つのグループになります。\n離れた点は、どこにも入れず外れ値（×）とします。",
            lambda f, p: (panel(f, moons, K, LEFT, "k-means"), panel(f, moons, H, RIGHT, "HDBSCAN")), 0.1, 6, poster=True)
    m.scene("3. まとまりがなければ「ない」と答える", "ひとかたまりのデータを渡すと、グループは1つも作られません。全ての点が×になりました。\nk-meansなら、このデータも必ず指定した数に分けます。",
            lambda f, p: (panel(f, smooth, None, LEFT, "元のデータ"), panel(f, smooth, S, RIGHT, "HDBSCAN")), 0.1, 6)
    m.scene("4. 境目が近いと、外れ値が増える", f"2つのまとまりのすそが重なるデータです。{left_out:.0%}がどちらにも入りませんでした。\n全員をどこかに入れたいなら、k-meansのほうが向いています。",
            lambda f, p: (panel(f, near, None, LEFT, "元のデータ"), panel(f, near, N, RIGHT, "HDBSCAN")), 0.1, 6)
    return m.close()


if __name__ == "__main__":
    build({"density": density, "compare": compare}, Path(__file__).resolve().parents[1] / "assets")
