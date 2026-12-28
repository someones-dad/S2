"""Isolation Forestの解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py            （全て）
    python make_videos.py isolate    （1本だけ）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

LEFT, RIGHT = [0.07, 0.24, 0.40, 0.58], [0.56, 0.24, 0.40, 0.58]


def points():
    import numpy as np
    rng = np.random.default_rng(3)
    X = np.vstack([rng.normal((4.2, 4.6), 0.95, (150, 2)), [[8.6, 8.3]]])
    normal = int(np.argmin(((X[:-1] - [4.2, 4.6]) ** 2).sum(1)))
    return X, normal, len(X) - 1


def cuts(X, who, rng):
    """1点が孤立するまで、無作為に選んだ変数・位置で区切る。各段階の (範囲, 軸, 位置) を返す。"""
    import numpy as np
    inside, box, history = np.ones(len(X), bool), [0.0, 10.0, 0.0, 10.0], []
    while inside.sum() > 1 and len(history) < 60:
        k = int(rng.integers(2))
        low, high = X[inside, k].min(), X[inside, k].max()
        at = rng.uniform(low, high)
        history.append((list(box), k, at))
        keep_low = X[who, k] <= at
        inside &= (X[:, k] <= at) == keep_low
        box[2 * k + (1 if keep_low else 0)] = at
    return history, box


def isolate(path):
    import numpy as np

    X, normal, odd = points()
    # 平均的な回数の例を見せるため、多数回試した中から中央値に当たるものを選ぶ
    runs = {who: [cuts(X, who, np.random.default_rng(s)) for s in range(400)] for who in (odd, normal)}
    lengths = {who: np.array([len(h) for h, _ in r]) for who, r in runs.items()}
    chosen = {who: runs[who][int(np.abs(lengths[who] - np.median(lengths[who])).argmin())] for who in runs}

    def scene(fig, who, count, blend, box):
        from matplotlib.patches import Rectangle
        history, last = chosen[who]
        ax = fig.add_axes(box)
        count = min(count, len(history))
        for i in range(count):
            (x0, x1, y0, y1), k, at = history[i]
            t = blend if i == count - 1 else 1
            if k == 0:
                ax.plot([at, at], [y0, y0 + (y1 - y0) * t], color=ds.ORANGE, lw=2)
            else:
                ax.plot([x0, x0 + (x1 - x0) * t], [at, at], color=ds.ORANGE, lw=2)
        area = history[count][0] if count < len(history) else last
        ax.add_patch(Rectangle((area[0], area[2]), area[1] - area[0], area[3] - area[2], color=ds.PALE, alpha=.6, lw=0, zorder=0))
        ax.scatter(*X.T, s=26, color=ds.SUB, alpha=.6, lw=0)
        ax.scatter(*X[who], s=170, color=ds.BLUE if who == normal else ds.ORANGE, edgecolor=ds.INK, lw=1.5, zorder=5,
                   marker="o" if who == normal else "D")
        ax.set(xlim=(0, 10), ylim=(0, 10), xticks=[], yticks=[])
        ax.grid(False)

    BIG = [0.29, 0.19, 0.42, 0.66]

    def run(who):
        total = len(chosen[who][0])

        def draw(fig, p):
            position = p * total * 0.9999
            i = int(position)
            scene(fig, who, i + 1, part(position - i, 0, .7) if p < 1 else 1, BIG)
            fig.text(0.95, 0.925, f"区切り {i + 1}回", ha="right", va="center", fontsize=20, color=ds.ORANGE)
        return draw

    def raw(fig, p):
        ax = fig.add_axes(BIG)
        ax.scatter(*X.T, s=26, color=ds.SUB, alpha=.6, lw=0)
        ax.scatter(*X[odd], s=170, color=ds.ORANGE, edgecolor=ds.INK, lw=1.5, marker="D")
        ax.scatter(*X[normal], s=170, color=ds.BLUE, edgecolor=ds.INK, lw=1.5)
        ax.annotate("離れた点", X[odd], xytext=(-14, 0), textcoords="offset points", ha="right", va="center", fontsize=16)
        ax.set(xlim=(0, 10), ylim=(0, 10), xticks=[], yticks=[])

    def both(fig, p):
        for who, box in ((odd, [0.07, 0.24, 0.40, 0.56]), (normal, [0.54, 0.24, 0.40, 0.56])):
            scene(fig, who, 99, 1, box)
            fig.text(box[0], 0.835, f"{'離れた点' if who == odd else '群れの中の点'}: {len(chosen[who][0])}回で孤立", fontsize=18, va="center")

    m = Movie(path)
    m.scene("1. 仲間から離れた点を見つけたい", "オレンジは群れから離れた点、青は群れの中の点です。\nどちらも「無作為に区切って、1点だけになるまでの回数」を数えます。", raw, 0.1, 4.5)
    m.scene("2. 離れた点は、すぐに孤立する", "縦か横かも、位置も、でたらめに区切ります。薄い青が、目当ての点を含む範囲です。\n周りに仲間がいないので、少ない回数で1点だけになります。", run(odd), 1.1 * len(chosen[odd][0]), 3)
    m.scene("3. 群れの中の点は、なかなか孤立しない", "周りに仲間が多いため、何度も区切らないと1点だけになりません。", run(normal), min(9, .7 * len(chosen[normal][0])), 3)
    m.scene("4. 孤立までの回数が、異常さの物差しになる", f"400回試すと、平均は離れた点が{lengths[odd].mean():.1f}回、群れの中の点が{lengths[normal].mean():.1f}回でした。\n「正常とは何か」を教えなくても、異常らしさを測れます。", both, 0.1, 5.5, poster=True)
    return m.close()


def forest(path):
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    from sklearn.ensemble import IsolationForest

    X, normal, odd = points()
    side = np.linspace(0, 10, 90)
    mesh = np.stack(np.meshgrid(side, side), -1).reshape(-1, 2)
    counts = [1, 2, 3, 5, 10, 20, 50, 100, 200]
    maps, marks = {}, {}
    for t in counts:
        model = IsolationForest(n_estimators=t, max_samples=128, random_state=2).fit(X)
        maps[t] = -model.score_samples(mesh).reshape(90, 90)
        marks[t] = -model.score_samples(X)
    cmap = LinearSegmentedColormap.from_list("o", ["#ffffff", "#fbd3bd", ds.ORANGE])
    top = np.sort(marks[200])[::-1]

    def show(fig, t, box=(0.07, 0.20, 0.40, 0.64)):
        ax = fig.add_axes(box)
        ax.imshow(maps[t], origin="lower", extent=(0, 10, 0, 10), cmap=cmap, vmin=.35, vmax=.8, aspect="auto")
        ax.scatter(*X.T, s=22, color=ds.INK, alpha=.6, lw=0)
        ax.set(xlim=(0, 10), ylim=(0, 10), xticks=[], yticks=[])
        ax.grid(False)

    def bars(fig, t):
        ax = fig.add_axes(RIGHT)
        ax.barh([1, 0], [marks[t][odd], marks[t][normal]], color=[ds.ORANGE, ds.BLUE], height=.5)
        ax.axvline(.5, color=ds.SUB, lw=1.5, ls="--")
        ax.set_yticks([1, 0], ["離れた点", "群れの中"])
        ax.set(xlim=(0, 1), ylim=(-.7, 1.7), xlabel="異常スコア（破線の0.5前後が普通）")
        ax.grid(False)
        for y, v in ((1, marks[t][odd]), (0, marks[t][normal])):
            ax.text(v + .02, y, f"{v:.2f}", va="center", fontsize=17,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
        fig.text(0.95, 0.925, f"木 {t}本", ha="right", va="center", fontsize=20, color=ds.ORANGE)

    def grow(fig, p):
        t = counts[min(len(counts) - 1, int(p * len(counts)))]
        show(fig, t)
        bars(fig, t)

    def ranking(fig, p):
        ax = fig.add_axes([0.09, 0.24, 0.86, 0.58])
        ax.hist(marks[200], np.linspace(.35, .85, 44), color=ds.BLUE, rwidth=.9)
        k = ease(p)
        line = .85 - (.85 - top[4]) * k
        ax.axvline(line, color=ds.ORANGE, lw=3)
        ax.axvspan(line, .85, color=ds.ORANGE, alpha=.12, lw=0)
        ax.annotate("離れた点", (top[0], 1), xytext=(0, 34), textcoords="offset points", ha="center", fontsize=16,
                    arrowprops={"arrowstyle": "-|>", "color": ds.INK})
        ax.set(xlim=(.35, .85), xlabel="異常スコア", ylabel="件数")
        fig.text(0.95, 0.925, f"候補 {int((marks[200] >= line - 1e-9).sum())}件", ha="right", va="center", fontsize=20, color=ds.ORANGE)

    m = Movie(path)
    m.scene("1. 1回の区切りだけでは、でたらめ", "1組の区切り（1本の木）から求めた異常らしさの地図です。濃いほど異常とみなします。\n無作為なので、群れの中にも濃い場所が残り、結果は安定しません。", lambda f, p: (show(f, 1), bars(f, 1)), 0.1, 5)
    m.scene("2. 木を増やして平均すると、形が見えてくる", "偶然の当たり外れが打ち消し合い、群れの輪郭が浮かび上がります。", grow, 9, 1.5)
    m.scene("3. 森の平均が、異常スコア", "群れの中は0.5より低く、離れるほど1に近づきます。このスキルでは300本の平均を使います。", lambda f, p: (show(f, 200), bars(f, 200)), 0.1, 4, poster=True)
    m.scene("4. どこまでを候補とするかは、人が決める", "スコアは順位を付けるだけで、「ここから異常」という線は引いてくれません。\n線を下げれば候補は増えます。5件に広げると、はっきり離れていない点まで含まれます。", ranking, 4, 5)
    return m.close()


if __name__ == "__main__":
    build({"isolate": isolate, "forest": forest}, Path(__file__).resolve().parents[1] / "assets")
