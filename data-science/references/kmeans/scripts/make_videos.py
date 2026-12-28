"""k-meansの解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py          （全て）
    python make_videos.py steps    （1本だけ）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

LEFT, RIGHT = [0.07, 0.24, 0.40, 0.58], [0.56, 0.24, 0.40, 0.58]

COLORS = [ds.BLUE, ds.ORANGE, ds.AQUA]
MARKERS = ["o", "s", "^"]


def lloyd(X, centers, rounds=20):
    """割り当てと中心の移動を繰り返し、途中経過を全て返す。"""
    import numpy as np
    history = []
    for _ in range(rounds):
        label = ((X[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
        moved = np.array([X[label == k].mean(0) if (label == k).any() else centers[k] for k in range(len(centers))])
        history.append((centers, label, moved))
        if np.allclose(moved, centers):
            break
        centers = moved
    return history


def groups(ax, X, label, centers=None, size=34, alpha=0.75):
    for k in range(int(label.max()) + 1):
        ax.scatter(*X[label == k].T, s=size, color=COLORS[k], marker=MARKERS[k], alpha=alpha, lw=0)
    if centers is not None:
        for k, c in enumerate(centers):
            ax.scatter(*c, s=420, color=COLORS[k], marker=MARKERS[k], edgecolor=ds.INK, lw=2.5, zorder=5)


def steps(path):
    import numpy as np

    rng = np.random.default_rng(7)
    X = np.vstack([rng.normal(c, s, (n, 2)) for c, s, n in (((3, 7), .9, 70), ((7.5, 7.2), .85, 60), ((5.6, 2.8), 1.0, 80))])
    history = lloyd(X, np.array([[1.6, 2.2], [3.2, 3.4], [4.6, 1.6]]))
    BOX = [0.25, 0.20, 0.50, 0.65]

    def axis(fig):
        ax = fig.add_axes(BOX)
        ax.set(xlim=(0, 10.5), ylim=(0, 10), xlabel="来店回数", ylabel="1回あたりの購入額", xticks=[], yticks=[])
        return ax

    def cost(centers, label):
        return ((X - centers[label]) ** 2).sum()

    def raw(fig, p, centers=False):
        ax = axis(fig)
        ax.scatter(*X.T, s=34, color=ds.SUB, alpha=0.6, lw=0)
        if centers:
            for k, c in enumerate(history[0][0]):
                ax.scatter(*c, s=420 * ease(p) + 1, color=COLORS[k], marker=MARKERS[k], edgecolor=ds.INK, lw=2.5, zorder=5)

    def assign(fig, p):
        ax = axis(fig)
        centers, label, _ = history[0]
        near = np.linalg.norm(X - centers[label], axis=1)
        done = near <= near.max() * ease(p) + 1e-9
        ax.scatter(*X[~done].T, s=34, color=ds.SUB, alpha=0.6, lw=0)
        for k in range(3):
            ax.scatter(*X[done & (label == k)].T, s=34, color=COLORS[k], marker=MARKERS[k], alpha=.75, lw=0)
            ax.scatter(*centers[k], s=420, color=COLORS[k], marker=MARKERS[k], edgecolor=ds.INK, lw=2.5, zorder=5)

    def move(fig, p):
        ax = axis(fig)
        centers, label, moved = history[0]
        groups(ax, X, label, centers + (moved - centers) * ease(p))
        for a, b in zip(centers, moved):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=ds.INK, lw=1.5, ls=":")

    def loop(fig, p):
        position = p * (len(history) - 1) * 0.9999
        i = 1 + min(len(history) - 2, int(position))
        centers, label, moved = history[i]
        ax = axis(fig)
        t = part(position % 1, .4, .9) if p < 1 else 1
        now = centers + (moved - centers) * t
        groups(ax, X, label, now)
        fig.text(0.95, 0.925, f"{i + 1}回目  ばらつき {cost(now, label):.0f}", ha="right", va="center", fontsize=20, color=ds.BLUE)

    def final(fig, p):
        groups(axis(fig), X, history[-1][1], history[-1][2])

    m = Movie(path)
    m.scene("1. 似た顧客どうしに分けたい", "点が1人の顧客です。正解のグループは誰も教えてくれません。ここでは3つに分けます。", lambda f, p: raw(f, p), 0.1, 3.5)
    m.scene("2. 仮の中心を3つ置く", "大きな印がグループの中心です。最初の位置は仮のもので、わざと偏らせています。", lambda f, p: raw(f, p, True), 1, 3)
    m.scene("3. 各点を、いちばん近い中心に割り当てる", "近さだけで色を決めます。最初の中心が悪いので、まだ不自然な分け方です。", assign, 3, 2.5)
    m.scene("4. 中心を、割り当てられた点の平均へ動かす", "グループの真ん中に中心を移します。すると、近い中心が変わる点が出てきます。", move, 2.5, 2.5)
    m.scene("5. 割り当てと移動を繰り返す", "繰り返すたびに、中心からのばらつきが小さくなります。", loop, 2.0 * (len(history) - 1), 1.5)
    m.scene("6. 動かなくなったら完成", f"この例では{len(history)}回で落ち着きました。最初の位置で結果が変わることがあるため、\nこのスキルでは位置を変えて10回試し、ばらつきが最小の結果を使います。", final, 0.1, 5.5, poster=True)
    return m.close()


def choose(path):
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_samples

    rng = np.random.default_rng(2)
    X = np.vstack([rng.normal(c, .75, (55, 2)) for c in ((2.2, 7.4), (7.6, 7.6), (5, 2.5))])
    ks = list(range(2, 9))
    labels = {k: KMeans(n_clusters=k, n_init=10, random_state=0).fit(X).labels_ for k in ks}
    score = {k: float(silhouette_samples(X, labels[k]).mean()) for k in ks}
    best = max(score, key=score.get)
    who = int(np.argmin(((X - [5.0, 3.6]) ** 2).sum(1)))

    def outline(ax, label):
        """8つまで分けるため、色ではなく外枠で囲んで区別する。"""
        from scipy.spatial import ConvexHull
        ax.scatter(*X.T, s=30, color=ds.SUB, alpha=0.7, lw=0)
        for k in range(label.max() + 1):
            pts = X[label == k]
            if len(pts) > 2:
                hull = pts[ConvexHull(pts).vertices]
                middle = hull.mean(0)
                hull = middle + (hull - middle) * 1.12
                ax.fill(*hull.T, facecolor=ds.PALE, edgecolor=ds.BLUE, alpha=0.45, lw=2)
        ax.set(xlim=(0, 10), ylim=(0, 10), xticks=[], yticks=[])

    def distances(fig, p):
        ax = fig.add_axes([0.25, 0.20, 0.50, 0.65])
        label = labels[3]
        own = label == label[who]
        others = [k for k in range(3) if k != label[who]]
        near = min(others, key=lambda k: np.linalg.norm(X[label == k] - X[who], axis=1).mean())
        ax.scatter(*X.T, s=30, color=ds.SUB, alpha=0.6, lw=0)
        a, b = part(p, 0, .45), part(p, .5, .95)
        for q in X[own]:
            ax.plot([X[who, 0], q[0]], [X[who, 1], q[1]], color=ds.BLUE, lw=1, alpha=0.5 * a)
        for q in X[label == near]:
            ax.plot([X[who, 0], q[0]], [X[who, 1], q[1]], color=ds.ORANGE, lw=1, alpha=0.4 * b)
        ax.scatter(*X[who], s=170, color=ds.INK, zorder=5)
        ax.set(xlim=(0, 10), ylim=(0, 10), xticks=[], yticks=[])

    def compare(fig, p):
        i = min(len(ks) - 1, int(p * len(ks)))
        k = ks[i]
        ax = fig.add_axes(LEFT)
        outline(ax, labels[k])
        ax.set_title(f"{k}グループに分けた場合", loc="left", fontsize=16, color=ds.SUB)
        curve(fig, i)

    def curve(fig, i, mark=False):
        ax = fig.add_axes(RIGHT)
        ax.plot(ks[:i + 1], [score[k] for k in ks[:i + 1]], color=ds.BLUE, lw=3, marker="o", ms=9)
        ax.set(xlim=(1.6, 8.4), ylim=(0, 0.9), xlabel="グループの数", xticks=ks)
        ax.set_title("シルエット係数", loc="left", fontsize=16, color=ds.SUB)
        if mark:
            ax.scatter([best], [score[best]], s=420, facecolor="none", edgecolor=ds.INK, lw=2.5, zorder=5)

    def final(fig, p):
        ax = fig.add_axes(LEFT)
        outline(ax, labels[best])
        ax.set_title(f"{best}グループを採用", loc="left", fontsize=16, color=ds.SUB)
        curve(fig, len(ks) - 1, True)

    m = Movie(path)
    m.scene("1. いくつに分けるかは、自分で決める", "k-meansは、指定した数に必ず分けます。良い数を選ぶには、分け方の良し悪しを測る物差しが要ります。",
            lambda f, p: outline(f.add_axes([0.25, 0.20, 0.50, 0.65]), labels[5]), 0.1, 4)
    m.scene("2. 1点ごとに「仲間への近さ」を測る", "青は同じグループの点まで、オレンジは隣のグループの点までの距離です。\n青が短くオレンジが長いほど、良い分け方です。これを−1〜1で表したのがシルエット係数です。", distances, 4, 4)
    m.scene("3. グループの数を変えて比べる", "分けすぎると、本来1つのまとまりが割れ、隣との距離が近くなって値が下がります。", compare, 9, 1)
    m.scene("4. 最も高い数を選ぶ", f"この例では{best}グループが最良です。値が近い数が複数あれば、使い道に合うほうを選びます。", final, 0.1, 5, poster=True)
    return m.close()


def limits(path):
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.datasets import make_moons

    rng = np.random.default_rng(0)
    truth = np.repeat([0, 1], 90)
    # 横軸（年収）は桁が大きいだけで無関係、縦軸（来店回数）に本当の違いがある
    X = np.column_stack([rng.normal(500, 120, 180), np.where(truth == 0, 4, 12) + rng.normal(0, 1.2, 180)])
    raw = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X).labels_
    Z = (X - X.mean(0)) / X.std(0)
    good = KMeans(n_clusters=2, n_init=10, random_state=0).fit(Z).labels_
    moons, _ = make_moons(260, noise=0.06, random_state=0)
    bad = KMeans(n_clusters=2, n_init=10, random_state=0).fit(moons).labels_

    def pair(fig, data, label, title, box, names=True, equal=False):
        ax = fig.add_axes(box)
        groups(ax, data, label) if label is not None else ax.scatter(*data.T, s=34, color=ds.SUB, alpha=.7, lw=0)
        ax.set_title(title, loc="left", fontsize=16, color=ds.SUB)
        if names:
            ax.set(xlabel="年収（万円）", ylabel="来店回数")
        if equal:
            ax.set_aspect("equal")
            ax.set(xticks=[], yticks=[])
        return ax

    def scaled(fig, p):
        t = ease(p)
        pair(fig, X, raw, "そのまま分けた場合", LEFT)
        ax = pair(fig, Z, good if p > .75 else None, "大きさをそろえて分けた場合", RIGHT)
        span = 8 - 5 * t
        ax.set(xlim=(-3, 3), ylim=(-span, span), xlabel="年収（標準化）", ylabel="来店回数（標準化）")

    m = Movie(path)
    m.scene("1. 上下2つのまとまりがあるデータ", "来店回数の多い人と少ない人に分かれています。年収は、分かれ方と関係がありません。", lambda f, p: pair(f, X, None, "元のデータ", LEFT), 0.1, 3.5)
    m.scene("2. そのままでは、数字の大きい列に引きずられる", "年収は数百、来店回数は十数回。距離を測ると年収の差ばかりが効き、\n左右に分かれてしまいます。",
            lambda f, p: pair(f, X, raw, "そのまま分けた場合", LEFT), 0.1, 4.5)
    m.scene("3. 大きさをそろえると、正しく分かれる", "平均0、標準偏差1にそろえる（標準化）と、両方の列が対等に扱われます。\nこのスキルでは、変換のときに自動で行います。", scaled, 3, 4, poster=True)
    m.scene("4. 丸くないまとまりは苦手", "人の目には三日月が2つ見えますが、k-meansは中心からの近さで分けるため、途中で切ってしまいます。\nこのような形が予想されるときは、別の手法が必要です。",
            lambda f, p: (pair(f, moons, None, "元のデータ", LEFT, False, True), pair(f, moons, bad, "k-meansの結果", RIGHT, False, True)), 0.1, 6)
    return m.close()


if __name__ == "__main__":
    build({"steps": steps, "choose": choose, "limits": limits}, Path(__file__).resolve().parents[1] / "assets")
