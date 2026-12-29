"""ランダムフォレストの解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py          （全て）
    python make_videos.py forest    （1本だけ）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

import numpy as np  # noqa: E402

LEFT, RIGHT, MIDDLE = [0.07, 0.24, 0.40, 0.58], [0.56, 0.24, 0.40, 0.58], [0.25, 0.20, 0.50, 0.65]

def customers(n, seed):
    """丸く広がる境目と、例外を持つデータ。"""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 10, (n, 2))
    y = ((X[:, 0] - 3.5) ** 2 + (X[:, 1] - 6) ** 2 < 9).astype(int)
    return X, np.where(rng.random(n) < 0.12, 1 - y, y)


def surface(ax, area, X, y, title=None, size=24):
    from matplotlib.colors import LinearSegmentedColormap
    soft = LinearSegmentedColormap.from_list("s", ["#cfe3fc", "#ffffff", "#fcd3bd"])
    ax.imshow(area, extent=(0, 10, 0, 10), origin="lower", aspect="auto", cmap=soft, vmin=0, vmax=1, interpolation="nearest")
    ax.scatter(*X[y == 0].T, s=size, color=ds.BLUE, marker="o", alpha=.8, lw=0)
    ax.scatter(*X[y == 1].T, s=size, color=ds.ORANGE, marker="s", alpha=.85, lw=0)
    ax.set(xlim=(0, 10), ylim=(0, 10), xticks=[], yticks=[])
    ax.grid(False)
    if title:
        ax.set_title(title, loc="left", fontsize=16, color=ds.SUB)


def forest(path):
    from sklearn.tree import DecisionTreeClassifier

    X, y = customers(260, 1)
    V, v = customers(2000, 2)
    gx, gy = np.meshgrid(np.linspace(0, 10, 160), np.linspace(0, 10, 160))
    G = np.c_[gx.ravel(), gy.ravel()]
    rng, areas, votes, picks = np.random.default_rng(0), [], [], []
    for i in range(200):
        pick = rng.integers(0, len(X), len(X))
        tree = DecisionTreeClassifier(max_features=1, min_samples_leaf=2, random_state=i).fit(X[pick], y[pick])
        areas.append(tree.predict_proba(G)[:, 1].reshape(gx.shape))
        votes.append(tree.predict_proba(V)[:, 1])
        picks.append(pick)
    count = np.arange(1, 201)
    mean_area = np.cumsum(areas, axis=0) / count[:, None, None]
    wrong = ((np.cumsum(votes, axis=0) / count[:, None] >= .5).astype(int) != v).mean(axis=1) * 100
    alone = np.mean([((q >= .5).astype(int) != v).mean() for q in votes]) * 100
    assert wrong[-1] < alone - 3
    empty = np.full(gx.shape, .5)

    def draw_data(fig, p):
        ax = fig.add_axes(LEFT)
        surface(ax, empty, X, y, "元のデータ")
        ax = fig.add_axes(RIGHT)
        k = int(ease(p) * len(X))
        times = np.bincount(picks[0][:k], minlength=len(X))
        ax.set(xlim=(0, 10), ylim=(0, 10), xticks=[], yticks=[])
        ax.grid(False)
        ax.scatter(*X.T, s=24, color="#dddddd", lw=0)
        for c, color, mark in ((0, ds.BLUE, "o"), (1, ds.ORANGE, "s")):
            keep = (times > 0) & (y == c)
            ax.scatter(*X[keep].T, s=24 * times[keep], color=color, marker=mark, alpha=.8, lw=0)
        ax.set_title(f"1本目の木に渡すデータ（{k}回引いた）", loc="left", fontsize=16, color=ds.SUB)

    def four(fig, p):
        for i in range(4):
            if p >= i / 4:
                ax = fig.add_axes([0.05 + .235 * i, 0.30, 0.215, 0.40])
                again = picks[i]
                surface(ax, areas[i], X[again], y[again], f"{i + 1}本目", 12)

    def average(fig, p):
        i = min(199, int(np.exp(ease(p) * np.log(200))) - 1) if p < 1 else 199
        ax = fig.add_axes(LEFT)
        surface(ax, mean_area[i], X, y, f"{i + 1}本の平均")
        ax = fig.add_axes(RIGHT)
        ax.plot(count[:i + 1], wrong[:i + 1], color=ds.BLUE, lw=3)
        ax.axhline(alone, color=ds.SUB, lw=1.5, ls="--")
        ax.text(200, alone + .4, "木1本ずつの平均", ha="right", va="bottom", fontsize=15, color=ds.SUB)
        ax.set(xscale="log", xlim=(1, 210), ylim=(wrong.min() - 2, max(wrong.max(), alone) + 3), xlabel="木の本数")
        ax.set_xticks([1, 3, 10, 30, 100, 200], ["1", "3", "10", "30", "100", "200"])
        ax.minorticks_off()
        ax.set_title("新しいデータで間違えた割合（%）", loc="left", fontsize=16, color=ds.SUB)

    m = Movie(path)
    m.scene("1. 1本の木は、例外に振り回される", "決定木を1本だけ細かく育てた結果です。背景の色が予測です。\nまわりと違う小さな島があちこちにできています。",
            lambda f, p: surface(f.add_axes(MIDDLE), areas[0], X[picks[0]], y[picks[0]], size=36), 0.1, 4.5)
    m.scene("2. 木ごとに、少し違うデータを渡す", "元のデータから、同じ件数になるまで重複ありで無作為に引きます。大きい点は何度も引かれたもの、\n灰色は選ばれなかったものです。質問の候補にする変数も、毎回無作為に絞ります。", draw_data, 4, 3.5)
    m.scene("3. すると、木ごとに違う間違え方をする", "大まかな形は似ていますが、細かい島の場所はばらばらです。", four, 4, 3)
    m.scene("4. 平均すると、ばらばらな間違いが打ち消し合う", f"共通する形だけが残り、境目がなめらかになります。\n間違いは、1本ずつの平均{alone:.0f}%から{wrong[-1]:.0f}%に減りました。", average, 8, 4, poster=True)
    return m.close()


def importance(path):
    from sklearn.ensemble import RandomForestRegressor

    rng = np.random.default_rng(4)
    names = ["駅からの距離", "広さ", "築年数", "掲載した曜日"]
    X = np.column_stack([rng.uniform(1, 20, 900), rng.uniform(20, 80, 900), rng.uniform(0, 40, 900), rng.integers(1, 8, 900)])
    y = 6 + .11 * X[:, 1] - .16 * X[:, 0] - .04 * X[:, 2] + rng.normal(0, .5, 900)
    model = RandomForestRegressor(200, min_samples_leaf=2, random_state=0).fit(X[:600], y[:600])
    T, t = X[600:], y[600:]
    error = lambda Z: float(np.sqrt(np.mean((model.predict(Z) - t) ** 2)))  # noqa: E731
    base, order, loss = error(T), rng.permutation(300), []
    for j in range(4):
        Z = T.copy()
        Z[:, j] = T[order, j]
        loss.append(error(Z))
    assert loss[1] > loss[0] > loss[2] > loss[3] and abs(loss[3] / base - 1) < .05
    rows = 6
    text = lambda j, v: f"{v:.0f}" + ["分", "㎡", "年", ""][j] if j < 3 else "月火水木金土日"[int(v) - 1]  # noqa: E731

    def table(fig, p, target=None):
        ax = fig.add_axes([0.05, 0.20, 0.52, 0.64])
        ax.set(xlim=(0, 4), ylim=(rows + .6, -.6))
        ax.axis("off")
        for j in range(4):
            ax.text(j + .5, 0, names[j], ha="center", va="center", fontsize=16, color=ds.INK if j == target else ds.SUB)
            for i in range(rows):
                if j == target:
                    ax.add_patch(ds_box(j, i + .55))
                row = i + 1
                if j == target:  # 列の中だけで、縦に入れ替える
                    row = 1 + i + (shift[i] - i) * ease(p)
                ax.text(j + .5, row, text(j, T[i, j]), ha="center", va="center", fontsize=18)

    def ds_box(j, i):
        from matplotlib.patches import Rectangle
        return Rectangle((j + .04, i), .92, 1.0, fc=ds.PALE, ec="none", zorder=0)

    shift = [3, 5, 1, 4, 0, 2]

    def bars(fig, upto, p=1.0):
        ax = fig.add_axes([0.72, 0.24, 0.24, 0.58])
        grow = [loss[j] / base - 1 if j < upto else (loss[j] / base - 1) * p if j == upto else 0 for j in range(4)]
        ax.barh(range(4), np.array(grow) * 100, height=.55, color=ds.BLUE)
        for j in range(4):
            if j < upto or (j == upto and p > .95):
                ax.text(max(grow[j], 0) * 100 + 6, j, f"+{max(grow[j], 0):.0%}", va="center", fontsize=16)
        ax.set(xlim=(0, max(loss) / base * 100 - 100 + 90), ylim=(3.6, -.6), xticks=[])
        ax.set_yticks(range(4), names, color=ds.INK)
        ax.grid(False)
        ax.set_title("誤差の増え方", loc="left", fontsize=16, color=ds.SUB)

    def shuffle(j):
        return lambda fig, p: (table(fig, part(p, 0, .55), j), bars(fig, j, part(p, .6, 1)))

    m = Movie(path)
    m.scene("1. どの変数が効いているかを確かめたい", "部屋の条件から家賃を予測する森です。木が200本もあると、ルールを読んで調べることはできません。", lambda f, p: table(f, 0), 0.1, 4)
    m.scene("2. 1列だけ、値をでたらめに入れ替える", "「駅からの距離」だけを別の部屋のものと入れ替えて予測します。\n森がこの列に頼っていたなら、予測が外れるようになります。", shuffle(0), 4, 3)
    m.scene("3. 広さを入れ替えると、もっと大きく外れる", "誤差の増え方が大きいほど、その変数に頼っていたことになります。", shuffle(1), 4, 2.5)
    m.scene("4. 築年数は、少しだけ効いている", "元に戻してから、次の列を入れ替えます。1列ずつ同じことを繰り返します。", shuffle(2), 3.5, 2)
    m.scene("5. 関係のない列は、入れ替えても変わらない", "曜日は家賃と無関係に作ったデータです。森はこの列をほとんど使っていません。\n増え方は「頼り具合」で、原因の強さではありません。", shuffle(3), 3.5, 5, poster=True)
    return m.close()


if __name__ == "__main__":
    build({"forest": forest, "importance": importance}, Path(__file__).resolve().parents[1] / "assets")
