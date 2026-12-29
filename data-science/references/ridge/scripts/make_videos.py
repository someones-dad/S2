"""リッジ回帰の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py          （全て）
    python make_videos.py shrink    （1本だけ）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

import numpy as np  # noqa: E402

LEFT, RIGHT, WIDE = [0.07, 0.24, 0.40, 0.58], [0.56, 0.24, 0.40, 0.58], [0.07, 0.24, 0.89, 0.58]


def solve(X, y, penalty):
    """係数の2乗に罰をつけた、最もずれの小さい係数（式を直接解く）。"""
    return np.linalg.solve(X.T @ X + penalty * np.eye(X.shape[1]), X.T @ y)


def twins(rng, n=40):
    """ほぼ同じ動きをする2つの変数。どちらも売上に3ずつ効く。"""
    base = rng.normal(0, 1, n)
    X = np.column_stack([base + rng.normal(0, .06, n), base + rng.normal(0, .06, n)])
    return X, X @ [3, 3] + rng.normal(0, 2, n)


def shrink(path):
    rng = np.random.default_rng(1)
    sets = [twins(rng) for _ in range(12)]
    plain = np.array([solve(X, y, 0) for X, y in sets])
    held = np.array([solve(X, y, 4) for X, y in sets])
    top = np.abs(plain).max() * 1.15
    test, answer = twins(np.random.default_rng(99), 400)
    error = [float(np.mean([np.sqrt(((test @ w - answer) ** 2).mean()) for w in found])) for found in (plain, held)]

    def pair(fig, p):
        X, y = sets[0]
        k = max(1, int(ease(p) * len(X)))
        ax = fig.add_axes(LEFT)
        ax.scatter(*X[:k].T, s=60, color=ds.SUB, lw=0)
        ax.set(xlim=(-3, 3), ylim=(-3, 3), xlabel="チラシの枚数（標準化）", ylabel="広告費（標準化）")
        ax = fig.add_axes(RIGHT)
        ax.scatter(X[:k, 0], y[:k], s=60, color=ds.BLUE, lw=0)
        ax.set(xlim=(-3, 3), ylim=(-22, 22), xlabel="チラシの枚数（標準化）")
        ax.set_title("売上（平均との差、万円）", loc="left", fontsize=16, color=ds.SUB)

    def jump(found, color):
        def draw(fig, p):
            ax = fig.add_axes(WIDE)
            k = min(len(found), int(p * len(found)) + 1)
            at = np.arange(len(found))
            ax.bar(at[:k] - .2, found[:k, 0], width=.36, color=color, label="チラシ")
            ax.bar(at[:k] + .2, found[:k, 1], width=.36, color="#a8a8a8", label="広告費")
            ax.axhline(3, color=ds.INK, lw=1.5, ls="--")
            ax.text(-.6, 3.5, "本当の値 3", fontsize=14, bbox=dict(fc="#fcfcfc", ec="none", pad=1))
            ax.axhline(0, color=ds.SUB, lw=1)
            ax.set(xlim=(-.7, len(found) - .3), ylim=(-top, top))
            ax.set_xticks(at, [f"{i + 1}" for i in at])
            ax.set_xlabel("何回目に集めたデータか")
            ax.set_title("係数", loc="left", fontsize=16, color=ds.SUB)
            ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False, fontsize=15)
            ax.grid(axis="x", visible=False)
        return draw

    def why(fig, p):
        for spot, k, title in ((LEFT, 0, "正則化なし"), (RIGHT, 4, "リッジ回帰")):
            X, y = sets[0]
            ax = fig.add_axes(spot)
            a = np.linspace(-12, 18, 160)
            A, B = np.meshgrid(a, a)
            W = np.stack([A, B], -1)
            loss = ((W @ X.T - y) ** 2).sum(-1) + k * (W ** 2).sum(-1)
            low = loss.min()
            ax.contourf(A, B, loss, levels=low + np.array([0, 4, 16, 50, 150]), colors=["#1f6fd0", "#6aa9ee", "#a9cdf6", "#dceafb"], alpha=ease(p))
            best = solve(X, y, k)
            ax.scatter(*best, s=130, color=ds.ORANGE, zorder=4)
            ax.set(xlim=(-12, 18), ylim=(-12, 18), xlabel="チラシの係数", ylabel="広告費の係数")
            ax.set_title(title, loc="left", fontsize=16, color=ds.SUB)

    m = Movie(path)
    m.scene("1. 似た動きをする2つの変数", "チラシを増やす月は広告費も増やしていたため、2つはほぼ同じ動きです。\nどちらも本当は3ずつ効きます。", pair, 2.5, 3)
    m.scene("2. データを集め直すたびに、係数が暴れる", "「片方が大きなプラス、もう片方が大きなマイナス」でも合計は同じになるため、\n割り振りが定まりません。", jump(plain, ds.ORANGE), 4.5, 3)
    m.scene("3. 係数の大きさに、罰をつける", "濃いほど、ずれが小さい場所です。左は谷が細長く、少しのことで答えが動きます。\n罰を加えると谷が丸くなり、答えが1か所に決まります。", why, 2, 6)
    m.scene("4. 係数が落ち着き、似た変数で分け合う", f"データを集め直しても、どちらも3に近い値になります。新しいデータでの誤差は{error[0]:.2f}と{error[1]:.2f}で、\nほぼ同じです。この例で良くなったのは、当たりやすさではなく、係数の安定です。", jump(held, ds.BLUE), 4.5, 4.5, poster=True)
    return m.close()


def strength(path):
    rng = np.random.default_rng(6)
    n, d = 45, 15
    hidden = rng.normal(0, 1, (n + 400, 4))
    X = hidden @ rng.normal(0, 1, (4, d)) + rng.normal(0, .5, (n + 400, d))
    X /= X[:n].std(0)
    y = X @ rng.normal(0, 1, d) + rng.normal(0, 4, n + 400)
    train, held, target, answer = X[:n], X[n:], y[:n], y[n:]
    grid = np.logspace(-1.5, 3.5, 90)
    ways = np.array([solve(train, target, g) for g in grid])
    miss = np.sqrt(((held @ ways.T - answer[:, None]) ** 2).mean(0))
    seen = np.sqrt(((train @ ways.T - target[:, None]) ** 2).mean(0))
    best = int(miss.argmin())

    def lines(fig, k, spot=LEFT):
        ax = fig.add_axes(spot)
        for j in range(d):
            ax.plot(grid[:k], ways[:k, j], color=ds.BLUE, lw=2, alpha=.65)
        ax.axhline(0, color=ds.SUB, lw=1)
        ax.set(xscale="log", xlim=(grid[0], grid[-1]), ylim=(ways.min() * 1.1, ways.max() * 1.1), xlabel="罰の強さ（右ほど強い）")
        ax.set_title("15個の変数の係数", loc="left", fontsize=16, color=ds.SUB)
        return ax

    def errors(fig, k, both=True):
        ax = fig.add_axes(RIGHT)
        ax.plot(grid[:k], seen[:k], color="#a8a8a8", lw=3, label="学習に使ったデータ")
        ax.plot(grid[:k], miss[:k], color=ds.ORANGE, lw=3.5, label="使っていないデータ")
        ax.set(xscale="log", xlim=(grid[0], grid[-1]), ylim=(0, max(miss.max(), seen.max()) * 1.05), xlabel="罰の強さ（右ほど強い）")
        ax.set_title("誤差", loc="left", fontsize=16, color=ds.SUB)
        ax.legend(loc="lower right", frameon=False, fontsize=15)
        return ax

    def first(fig, p):
        lines(fig, max(2, int(ease(p) * len(grid))), WIDE)

    def second(fig, p):
        k = max(2, int(ease(p) * len(grid)))
        lines(fig, k)
        errors(fig, k)

    def third(fig, p):
        for ax in (lines(fig, len(grid)), errors(fig, len(grid))):
            at = grid[0] * (grid[best] / grid[0]) ** ease(p)
            ax.axvline(at, color=ds.INK, lw=2, ls="--")
        if p >= 1:
            ax.scatter([grid[best]], [miss[best]], s=130, color=ds.ORANGE, zorder=5)

    m = Movie(path)
    m.scene("1. 罰を強くすると、係数が0に近づく", "左端はほとんど罰がない状態です。強めるほど小さくなりますが、\nちょうど0にはならず、全ての変数が残ります。", first, 4, 3.5)
    m.scene("2. 弱すぎても、強すぎても外れる", "学習に使ったデータへの当てはまりは、罰が弱いほど良く見えます。\n使っていないデータでは、弱すぎると偶然まで覚え、強すぎると必要な関係まで消してしまいます。", second, 4.5, 5)
    m.scene("3. 使っていないデータで、強さを選ぶ", f"誤差が最も小さくなる強さを選びます。この例では、罰がほぼない場合の{miss[0]:.1f}から{miss[best]:.1f}に減りました。", third, 2.5, 4.5, poster=True)
    return m.close()


if __name__ == "__main__":
    build({"shrink": shrink, "strength": strength}, Path(__file__).resolve().parents[1] / "assets")
