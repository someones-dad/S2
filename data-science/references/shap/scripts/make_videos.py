"""SHAPの解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

GRAY = "#9a9a9a"

NAMES = ["契約月数", "問い合わせ", "利用時間"]


def split(path):
    import itertools

    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    # 解約の人工データで森を学習し、その予測を分ける
    rng = np.random.default_rng(1)
    n = 1500
    X = np.column_stack([rng.integers(1, 61, n), rng.poisson(1.2, n), rng.gamma(2, 3, n).round(1)])
    risk = -.6 - .045 * (X[:, 0] - 30) + .7 * (X[:, 1] - 1.2) - .22 * (X[:, 2] - 6) + .5 * ((X[:, 0] < 12) & (X[:, 1] >= 3))
    y = rng.random(n) < 1 / (1 + np.exp(-risk))
    model = RandomForestClassifier(200, min_samples_leaf=15, random_state=0).fit(X, y)
    f = lambda A: 100 * model.predict_proba(A)[:, 1]  # noqa: E731
    B = X[:150].astype(float)
    orders = list(itertools.permutations(range(3)))

    def coalition(x):
        """知っている変数の組ごとの、予測の平均。"""
        found = {}
        for size in range(4):
            for known in itertools.combinations(range(3), size):
                A = B.copy()
                A[:, list(known)] = x[list(known)]
                found[frozenset(known)] = float(f(A).mean())
        return found

    def steps(value, order):
        at, move = [value[frozenset()]], np.zeros(3)
        for k, j in enumerate(order):
            at.append(value[frozenset(order[:k + 1])])
            move[j] = at[-1] - at[-2]
        return at, move

    person = np.array([4., 4., 2.])
    value = coalition(person)
    base, goal = value[frozenset()], value[frozenset(range(3))]
    table = np.array([steps(value, o)[1] for o in orders])
    phi = table.mean(axis=0)
    assert abs(phi.sum() + base - goal) < 1e-9
    colors = [ds.BLUE, ds.ORANGE, ds.AQUA]
    texts = [f"契約月数 = {person[0]:.0f}か月", f"問い合わせ = {person[1]:.0f}回", f"利用時間 = {person[2]:.0f}時間"]

    def question(fig, p):
        ax = fig.add_axes([.2, .27, .7, .48])
        t = ease(p)
        ax.barh([1, 0], [base, base + (goal - base) * t], color=[GRAY, ds.ORANGE], height=.5)
        ax.set_yticks([1, 0], ["全員の平均", "Aさん"])
        ax.text(base + 1.5, 1, f"{base:.0f}%", va="center", fontsize=24)
        if p == 1:
            ax.text(goal + 1.5, 0, f"{goal:.0f}%", va="center", fontsize=24)
            ax.annotate("", (goal, .5), (base, .5), arrowprops={"arrowstyle": "<->", "color": ds.INK, "lw": 2})
            ax.text((base + goal) / 2, .56, f"この {goal - base:.0f}ポイントは、何のせい？", ha="center", fontsize=19)
        ax.set(xlim=(0, 100), ylim=(-.5, 1.5), xlabel="モデルが出した、解約する確率（%）")
        ax.grid(axis="y", visible=False)

    def walk(fig, p):
        for row, order in enumerate(((0, 1, 2), (1, 0, 2))):
            ax = fig.add_axes([.07, .56 - .32 * row, .88, .22])
            at, move = steps(value, order)
            for k, j in enumerate(order):
                t = part(p, row * .5 + k * .16, row * .5 + (k + 1) * .16)
                if t > 0:
                    ax.barh(0, move[j] * t, left=at[k], color=colors[j], height=.7)
                if t == 1:
                    ax.text(at[k] + move[j] / 2, .48, f"{NAMES[j]} {move[j]:+.0f}", ha="center", fontsize=17, color=ds.INK)
            ax.set(xlim=(base - 3, goal + 3), ylim=(-.4, .85), yticks=[])
            ax.set_title("→".join(NAMES[j] for j in order) + " の順に教える", fontsize=17, loc="left")
            ax.grid(False)
            if row == 0:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("解約する確率（%）")

    def average(fig, p):
        ax = fig.add_axes([.06, .2, .88, .63])
        ax.axis("off")
        ax.set(xlim=(0, 10), ylim=(-.6, 7.6))
        for j in range(3):
            ax.text(5.1 + 1.8 * j, 7, NAMES[j], ha="center", fontsize=19, color=ds.INK)
        for i, order in enumerate(orders):
            if p * 7 > i:
                ax.text(.1, 5.9 - i, "→".join(NAMES[j] for j in order), fontsize=17, va="center", color=ds.SUB)
                for j in range(3):
                    ax.text(5.1 + 1.8 * j, 5.9 - i, f"{table[i, j]:+.1f}", ha="center", va="center", fontsize=19)
        if p == 1:
            ax.axhline(.35, color=ds.INK, lw=1.5)
            ax.text(.1, -.2, "平均 ＝ SHAP値", fontsize=20, va="center", color=ds.BLUE)
            for j in range(3):
                ax.text(5.1 + 1.8 * j, -.2, f"{phi[j]:+.1f}", ha="center", va="center", fontsize=23, color=ds.BLUE)

    def total(fig, p):
        ax = fig.add_axes([.24, .25, .68, .56])
        at = base
        ax.plot([base, base], [-.55, 2.6], color=GRAY, ls="--", lw=2)
        rank = np.argsort(-abs(phi))
        for k, j in enumerate(rank):
            t = part(p, k / 3, (k + 1) / 3)
            ax.barh(k, phi[j] * t, left=at, color=ds.ORANGE if phi[j] > 0 else ds.BLUE, height=.55)
            if t == 1:
                ax.text(max(at, at + phi[j]) + .8, k, f"{phi[j]:+.1f}", va="center", fontsize=20)
            at += phi[j]
        ax.text(base, -.72, f"平均 {base:.0f}%", ha="center", fontsize=17, color=ds.SUB)
        if p == 1:
            ax.plot([goal, goal], [-.55, 2.6], color=ds.INK, lw=2)
            ax.text(goal, -.72, f"Aさん {goal:.0f}%", ha="center", fontsize=17)
        ax.set_yticks(range(3), [texts[j] for j in rank])
        ax.set(ylim=(2.6, -1), xlim=(base - 8, goal + 9), xlabel="解約する確率（%）")
        ax.grid(axis="y", visible=False)

    some = X[200:320].astype(float)
    every = np.array([[np.mean([steps(v, o)[1][j] for o in orders]) for j in range(3)] for v in map(coalition, some)])
    place = np.argsort(np.abs(every).mean(axis=0))
    shake = rng.uniform(-.25, .25, every.shape)
    level = np.argsort(np.argsort(some, axis=0), axis=0) / len(some)

    def many(fig, p):
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("v", ["#a9cff8", "#0f4a99"])
        ax = fig.add_axes([.14, .25, .8, .56])
        k = max(1, int(len(some) * ease(p)))
        for i, j in enumerate(place):
            ax.scatter(every[:k, j], i + shake[:k, j], c=level[:k, j], cmap=cmap, vmin=0, vmax=1, s=55, lw=0)
        ax.axvline(0, color=ds.INK, lw=1.5)
        ax.set_yticks(range(3), [NAMES[j] for j in place])
        edge = abs(every).max() * 1.08
        ax.set(xlim=(-edge, edge), ylim=(-.5, 2.5), xlabel="SHAP値（ポイント）　濃い青: 値が大きい人　薄い青: 小さい人")
        ax.grid(axis="y", visible=False)

    m = Movie(path)
    m.scene("1. この予測は、なぜ高いのか", "モデルは、Aさんの解約する確率を平均よりずっと高く出しました。\nその差を、使った変数ごとに分けるのがSHAPです。", question, 2.5, 4)
    m.scene("2. 1つずつ教えて、予測の動きを見る", "平均から始めて、Aさんの情報を1つずつモデルに教えます。\n同じ情報でも、教える順番によって動く大きさが変わります。", walk, 6, 5)
    m.scene("3. 全ての順番で試して、平均する", "どの順番が正しいとは言えないので、6通りすべてを試して平均します。\nこの平均が、不公平のない分け方です。", average, 5, 5)
    m.scene("4. 足すと、ちょうど予測になる", "平均の予測に3つのSHAP値を足すと、Aさんの予測にぴったり一致します。\n「なぜこの人なのか」を、数字で説明できます。", total, 4, 5, poster=True)
    m.scene("5. 大勢ぶんを並べると、全体の傾向が分かる", "1つの点が1人です。横に広い変数ほど、予測を大きく動かしています。\n薄い点が右にあれば、「値が小さいほど解約しやすい」とモデルが見ています。", many, 3, 5)
    return m.close()


if __name__ == "__main__":
    build({"split": split}, Path(__file__).resolve().parents[1] / "assets")
