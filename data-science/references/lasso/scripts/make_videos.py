"""ラッソ回帰の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py          （全て）
    python make_videos.py zero    （1本だけ）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

import numpy as np  # noqa: E402

LEFT, RIGHT, WIDE = [0.07, 0.24, 0.40, 0.58], [0.56, 0.24, 0.40, 0.58], [0.07, 0.24, 0.89, 0.58]


def solve(X, y, penalty, rounds=400):
    """係数の絶対値に罰をつけた答え。1つずつ、罰の分だけ0へ寄せる。"""
    n, w = len(y), np.zeros(X.shape[1])
    size = (X ** 2).sum(0) / n
    for _ in range(rounds):
        old = w.copy()
        for j in range(len(w)):
            pull = X[:, j] @ (y - X @ w + X[:, j] * w[j]) / n
            w[j] = np.sign(pull) * max(abs(pull) - penalty, 0) / size[j]
        if np.abs(w - old).max() < 1e-9:
            break
    return w


def zero(path):
    grid = np.linspace(-1.2, 3, 420)
    target = 1.2  # 罰がないときの、最も良い係数
    levels = np.linspace(0, 1.6, 80)
    lasso, ridge = np.maximum(target - levels, 0), target / (1 + levels)

    def curve(fig, spot, k, kind, title, color):
        ax = fig.add_axes(spot)
        fee = k * np.abs(grid) if kind == "l1" else k * grid ** 2 / 2
        total = (grid - target) ** 2 / 2 + fee
        ax.plot(grid, (grid - target) ** 2 / 2, color="#bdbdbd", lw=2.5, label="ずれ")
        ax.plot(grid, fee, color="#8a8a8a", lw=2.5, ls=":", label="罰")
        ax.plot(grid, total, color=color, lw=4, label="合計")
        at = max(target - k, 0) if kind == "l1" else target / (1 + k)
        ax.scatter([at], [(at - target) ** 2 / 2 + (k * at if kind == "l1" else k * at ** 2 / 2)], s=150, color=color, zorder=5)
        ax.axvline(0, color=ds.INK, lw=1)
        ax.set(xlim=(grid[0], grid[-1]), ylim=(0, 3.4), xlabel="係数")
        ax.set_title(f"{title}  最も低い場所 {at:.2f}", loc="left", fontsize=16, color=ds.SUB)
        ax.legend(loc="upper center", ncols=3, frameon=True, facecolor="#fcfcfc", edgecolor="none", framealpha=1, fontsize=14)

    def one(fig, p):
        curve(fig, [.25, .24, .5, .58], .6 * ease(p), "l1", "ラッソ回帰", ds.BLUE)

    def both(fig, p):
        k = .6 + 1.0 * ease(p)
        curve(fig, LEFT, k, "l1", "ラッソ回帰", ds.BLUE)
        curve(fig, RIGHT, k, "l2", "リッジ回帰", ds.ORANGE)

    def compare(fig, p):
        ax = fig.add_axes(WIDE)
        k = max(2, int(ease(p) * len(levels)))
        ax.plot(levels[:k], lasso[:k], color=ds.BLUE, lw=4, label="ラッソ回帰")
        ax.plot(levels[:k], ridge[:k], color=ds.ORANGE, lw=4, label="リッジ回帰")
        ax.axhline(0, color=ds.SUB, lw=1)
        ax.set(xlim=(0, 1.6), ylim=(-.08, 1.3), xlabel="罰の強さ")
        ax.set_title("選ばれる係数", loc="left", fontsize=16, color=ds.SUB)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False, fontsize=15)

    m = Movie(path)
    m.scene("1. 係数の絶対値に、罰をつける", "ずれだけなら1.2が最も良い係数です。\nそこに、0から離れるほど増える罰を足すと、最も低い場所が0へ寄ります。", one, 3.5, 3.5)
    m.scene("2. ラッソは、ちょうど0になる", "ラッソの罰は0のところで折れ曲がっているため、最も低い場所が0の角にはまります。\nリッジの罰は底が平らなので、0に近づいても、ちょうど0にはなりません。", both, 4.5, 4.5, poster=True)
    m.scene("3. 0になった変数は、使わなくてよい", "弱い効き目しかない変数から順に0になり、予測の式から外れます。\nこれが、変数が自動で絞り込まれる仕組みです。", compare, 3, 4)
    return m.close()


def select(path):
    rng = np.random.default_rng(11)
    n, d = 90, 14
    X = rng.normal(0, 1, (n + 500, d))
    truth = np.r_[3.2, -2.4, 1.6, 1.0, np.zeros(d - 4)]
    y = X @ truth + rng.normal(0, 3, n + 500)
    train, held, target, answer = X[:n], X[n:], y[:n], y[n:]
    grid = np.logspace(-2, np.log10(np.abs(train.T @ target).max() / n) + .02, 70)
    ways = np.array([solve(train, target, g) for g in grid])
    count = (np.abs(ways) > 1e-9).sum(1)
    miss = np.sqrt(((held @ ways.T - answer[:, None]) ** 2).mean(0))
    best = int(np.flatnonzero(miss <= miss.min() * 1.01)[-1])

    def lines(fig, k, spot):
        ax = fig.add_axes(spot)
        for j in range(d):
            ax.plot(grid[:k], ways[:k, j], color=ds.BLUE if j < 4 else "#b5b5b5", lw=3 if j < 4 else 1.8)
        ax.axhline(0, color=ds.SUB, lw=1)
        ax.set(xscale="log", xlim=(grid[0], grid[-1]), ylim=(ways.min() * 1.15, ways.max() * 1.15), xlabel="罰の強さ（右ほど強い）")
        ax.set_title("14個の変数の係数", loc="left", fontsize=16, color=ds.SUB)
        return ax

    def first(fig, p):
        k = max(2, int(ease(p) * len(grid)))
        lines(fig, k, WIDE)
        fig.text(.96, .925, f"残っている変数 {count[k - 1]}個", ha="right", va="center", fontsize=20, color=ds.ORANGE)

    def second(fig, p):
        at = grid[0] * (grid[best] / grid[0]) ** ease(p)
        lines(fig, len(grid), LEFT).axvline(at, color=ds.INK, lw=2, ls="--")
        ax = fig.add_axes(RIGHT)
        ax.plot(grid, miss, color=ds.ORANGE, lw=3.5)
        ax.axvline(at, color=ds.INK, lw=2, ls="--")
        ax.set(xscale="log", xlim=(grid[0], grid[-1]), ylim=(0, miss.max() * 1.08), xlabel="罰の強さ（右ほど強い）")
        ax.set_title("使っていないデータでの誤差", loc="left", fontsize=16, color=ds.SUB)
        fig.text(.96, .925, f"残っている変数 {count[int(np.abs(np.log(grid / at)).argmin())]}個", ha="right", va="center", fontsize=20, color=ds.ORANGE)

    # 何度もデータを引き直し、選ばれる割合を見る
    picks = np.array([np.abs(solve(train[i], target[i], grid[best])) > 1e-9 for i in (rng.integers(0, n, n) for _ in range(60))])

    def often(fig, p):
        ax = fig.add_axes(WIDE)
        k = max(1, int(ease(p) * len(picks)))
        share = picks[:k].mean(0)
        ax.bar(range(d), share, color=[ds.BLUE if j < 4 else "#b5b5b5" for j in range(d)], width=.65)
        ax.axhline(.8, color=ds.INK, lw=1.5, ls="--")
        ax.set(ylim=(0, 1.05))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_xticks(range(d), [f"変数{j + 1}" for j in range(d)], fontsize=12)
        ax.set_title(f"データを引き直して選ばれた割合（{k}回）", loc="left", fontsize=16, color=ds.SUB)
        ax.grid(axis="x", visible=False)

    m = Movie(path)
    m.scene("1. 罰を強めると、1つずつ消えていく", "14個の変数のうち、本当に効くのは青の4個だけです。\n灰色の、効かない変数から先に0になっていきます。", first, 5, 3.5)
    m.scene("2. 使っていないデータで、強さを選ぶ", f"誤差がほぼ最小のままで、変数が最も少なくなる強さを選びます。\nこの例では{count[best]}個が残りました。効かない変数が少し混ざることもあります。", second, 3, 5, poster=True)
    m.scene("3. たまたま選ばれていないかを確かめる", "データを引き直して何度もやり直すと、本当に効く変数は繰り返し選ばれます。\n選ばれる割合が低い変数は、重要だと言い切れません。", often, 4, 4.5)
    return m.close()


if __name__ == "__main__":
    build({"zero": zero, "select": select}, Path(__file__).resolve().parents[1] / "assets")
