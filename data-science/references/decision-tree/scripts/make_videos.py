"""決定木の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py          （全て）
    python make_videos.py grow    （1本だけ）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

import numpy as np  # noqa: E402

LEFT, RIGHT, MIDDLE = [0.07, 0.24, 0.40, 0.58], [0.56, 0.24, 0.40, 0.58], [0.25, 0.20, 0.50, 0.62]

def customers(n, seed):
    """解約しやすいのは、契約が短く問い合わせが多い人。一部は例外。"""
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(0, 60, n), rng.uniform(0, 10, n)])
    y = ((X[:, 0] < 24) & (X[:, 1] > 4)).astype(int)
    return X, np.where(rng.random(n) < 0.1, 1 - y, y)


def points(ax, X, y, size=42):
    ax.scatter(*X[y == 0].T, s=size, color=ds.BLUE, marker="o", alpha=.8, lw=0, label="継続")
    ax.scatter(*X[y == 1].T, s=size, color=ds.ORANGE, marker="s", alpha=.85, lw=0, label="解約")
    ax.set(xlim=(0, 60), ylim=(0, 10), xlabel="契約月数", ylabel="問い合わせ回数")
    ax.grid(False)


def legend(ax):
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False, fontsize=15, handletextpad=0.2)


def gini(y):
    return 2 * y.mean() * (1 - y.mean()) if len(y) else 0.0


def mixed(X, y, axis, cut):
    """区切ったあとの混ざり具合（ジニ不純度の件数つき平均）。"""
    low = X[:, axis] <= cut
    return low.mean() * gini(y[low]) + (~low).mean() * gini(y[~low])


def grow(path):
    X, y = customers(160, 3)
    cuts = np.linspace(2, 58, 113)
    score = np.array([mixed(X, y, 0, c) for c in cuts])
    c1 = cuts[score.argmin()]
    left = X[:, 0] <= c1
    ycuts = np.linspace(0.5, 9.5, 91)
    c2 = ycuts[np.argmin([mixed(X[left], y[left], 1, c) for c in ycuts])]
    parts = [(left & (X[:, 1] > c2)), (left & (X[:, 1] <= c2)), ~left]
    share = [y[m].mean() for m in parts]
    assert score.min() < min(mixed(X, y, 1, c) for c in ycuts)  # 最初の質問は契約月数で正しい

    def raw(fig, p):
        ax = fig.add_axes(MIDDLE)
        points(ax, X, y)
        legend(ax)

    def search(fig, p):
        i = int(ease(p) * (len(cuts) - 1))
        ax = fig.add_axes(LEFT)
        points(ax, X, y)
        ax.axvline(cuts[i], color=ds.INK, lw=3)
        ax = fig.add_axes(RIGHT)
        ax.plot(cuts[:i + 1], score[:i + 1], color=ds.BLUE, lw=3)
        ax.set(xlim=(0, 60), ylim=(score.min() - .03, gini(y) + .03), xlabel="区切る位置（契約月数）")
        ax.set_title("区切ったあとの混ざり具合（低いほど良い）", loc="left", fontsize=16, color=ds.SUB)
        if p >= 1:
            ax.scatter([c1], [score.min()], s=260, facecolor="none", edgecolor=ds.INK, lw=2.5, zorder=5)

    def first(fig, p):
        ax = fig.add_axes(MIDDLE)
        points(ax, X, y)
        ax.axvline(c1, color=ds.INK, lw=3)
        ax.text(c1 / 2, 10.2, f"{c1:.0f}か月以下", ha="center", fontsize=16)
        ax.text((c1 + 60) / 2, 10.2, f"{c1:.0f}か月超", ha="center", fontsize=16)

    def second(fig, p):
        first(fig, p)
        ax = fig.axes[0]
        t = part(p, 0, .7)
        ax.plot([0, c1 * t], [c2, c2], color=ds.INK, lw=3)

    def tree(fig, p):
        ax = fig.add_axes(LEFT)
        points(ax, X, y, 30)
        ax.plot([c1, c1], [0, 10], color=ds.INK, lw=3)
        ax.plot([0, c1], [c2, c2], color=ds.INK, lw=3)
        ax = fig.add_axes([0.50, 0.17, 0.48, 0.70])
        ax.set(xlim=(0, 10), ylim=(0, 10))
        ax.axis("off")

        def box(x, h, text, leaf=None):
            face = "white" if leaf is None else tuple(1 - (1 - np.array([0.96, 0.55, 0.30])) * leaf * .8)
            ax.text(x, h, text, ha="center", va="center", fontsize=17, linespacing=1.5, zorder=3,
                    bbox=dict(boxstyle="round,pad=0.5", fc=face, ec="#999999"))

        def branch(a, b, word, side):
            ax.plot([a[0], b[0], b[0]], [a[1], a[1], b[1]], color="#aaaaaa", lw=2, zorder=1)
            ax.text(b[0] + side * .15, (a[1] + b[1]) / 2 + .1, word, ha="left" if side > 0 else "right", va="center", fontsize=15, color=ds.SUB)
        branch((5.6, 8.8), (3.4, 5.2), "はい", -1)
        branch((5.6, 8.8), (8.6, 5.2), "いいえ", 1)
        branch((3.4, 5.2), (1.4, 1.6), "はい", -1)
        branch((3.4, 5.2), (5.6, 1.6), "いいえ", 1)
        box(5.6, 8.8, f"契約が{c1:.0f}か月以下？")
        box(3.4, 5.2, f"問い合わせが{c2:.1f}回超？")
        box(8.6, 5.2, f"解約 {share[2]:.0%}\n{parts[2].sum()}人", share[2])
        box(1.4, 1.6, f"解約 {share[0]:.0%}\n{parts[0].sum()}人", share[0])
        box(5.6, 1.6, f"解約 {share[1]:.0%}\n{parts[1].sum()}人", share[1])

    m = Movie(path)
    m.scene("1. 解約する人を、質問で見分けたい", "青い丸が継続した人、オレンジの四角が解約した人です。左上に解約が多く見えます。", raw, 0.1, 3.5)
    m.scene("2. 区切る位置を全て試す", "線を動かすたびに、左右それぞれで青とオレンジがどれだけ混ざっているかを計算します。", search, 5, 2)
    m.scene("3. いちばん混ざりが減る質問を採用", "全ての変数の、全ての位置を比べて1つ選びます。これが最初の質問です。", first, 0.1, 4)
    m.scene("4. 分けた先で、同じことを繰り返す", "左側だけを見て、また最もよい質問を探します。今度は問い合わせ回数が選ばれました。", second, 2, 3)
    m.scene("5. 質問をつなぐと、1本の木になる", "上から質問に答えていくと、行き着いた先の割合が予測になります。\nそのまま文章のルールとして読めます。", tree, 0.1, 6, poster=True)
    return m.close()


def size(path):
    from matplotlib.colors import LinearSegmentedColormap
    from sklearn.tree import DecisionTreeClassifier

    X, y = customers(260, 5)
    A, b, V, v = X[:130], y[:130], X[130:], y[130:]
    sizes = [2, 3, 4, 6, 8, 12, 16, 24]
    models = [DecisionTreeClassifier(max_leaf_nodes=k, random_state=0).fit(A, b) for k in sizes]
    wrong = [1 - m.score(A, b) for m in models]
    check = [1 - m.score(V, v) for m in models]
    best = int(np.argmin(check))
    assert check[-1] > check[best] and wrong[-1] < wrong[best]
    gx, gy = np.meshgrid(np.linspace(0, 60, 240), np.linspace(0, 10, 200))
    soft = LinearSegmentedColormap.from_list("s", ["#dcebfd", "#ffffff", "#fde0d0"])
    area = [m.predict_proba(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape) for m in models]

    def region(fig, i, X=A, y=b, box=LEFT, title=None):
        ax = fig.add_axes(box)
        ax.imshow(area[i], extent=(0, 60, 0, 10), origin="lower", aspect="auto", cmap=soft, vmin=0, vmax=1, interpolation="nearest")
        points(ax, X, y, 30)
        ax.set_title(title or f"ルール{sizes[i]}個の木", loc="left", fontsize=16, color=ds.SUB)

    def curves(fig, i, valid=True, mark=False):
        ax = fig.add_axes(RIGHT)
        x = np.arange(len(sizes))
        ax.plot(x[:i + 1], np.array(wrong[:i + 1]) * 100, color=ds.BLUE, lw=3, marker="o", ms=8)
        ax.text(x[i], wrong[i] * 100 - 1.6, "学習データ", color=ds.INK, fontsize=15, ha="right" if i > 3 else "left", va="top")
        if valid:
            ax.plot(x[:i + 1], np.array(check[:i + 1]) * 100, color=ds.ORANGE, lw=3, marker="s", ms=8)
            ax.text(x[i], check[i] * 100 + 1.6, "新しいデータ", color=ds.INK, fontsize=15, ha="right" if i > 3 else "left", va="bottom")
        if mark:
            ax.scatter([best], [check[best] * 100], s=420, facecolor="none", edgecolor=ds.INK, lw=2.5, zorder=5)
        ax.set(xlim=(-.4, len(sizes) - .6), ylim=(-4, max(max(wrong), max(check)) * 100 + 8), xlabel="ルールの数")
        ax.set_xticks(x, sizes)
        ax.set_title("間違えた割合（%）", loc="left", fontsize=16, color=ds.SUB)

    def step(fig, p):
        i = min(len(sizes) - 1, int(p * len(sizes)))
        region(fig, i)
        curves(fig, i, False)

    m = Movie(path)
    m.scene("1. ルールは、いくらでも増やせる", "背景の色が木の予測です。ルールを増やすと細かく区切られ、学習データの間違いは減り続けます。", step, 8, 1.5)
    m.scene("2. 新しいデータで試すと、逆に悪くなる", "細かい区切りは、たまたまそこにいた例外に合わせたものでした。\n新しいデータには当てはまりません。これを過学習と呼びます。",
            lambda f, p: (region(f, len(sizes) - 1, V, v, title=f"ルール{sizes[-1]}個の木と、新しいデータ"), curves(f, len(sizes) - 1)), 0.1, 6)
    m.scene("3. ちょうどよい大きさで止める", f"この例では{sizes[best]}個が最良です。このスキルは検証データで比べ、\n精度がほぼ同じなら、読みやすい小さな木を選びます。",
            lambda f, p: (region(f, best, V, v), curves(f, len(sizes) - 1, mark=True)), 0.1, 6, poster=True)
    return m.close()


if __name__ == "__main__":
    build({"grow": grow, "size": size}, Path(__file__).resolve().parents[1] / "assets")
