"""ARIMAの解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py          （全て）
    python make_videos.py steps    （1本だけ）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
import arima  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

import numpy as np  # noqa: E402

LEFT, RIGHT, WIDE = [0.07, 0.24, 0.40, 0.58], [0.56, 0.24, 0.40, 0.58], [0.07, 0.24, 0.89, 0.58]


def steps(path):
    """差を取る → 差の動きを予測する → 元の高さへ足し戻す。"""
    rng, n, ahead = np.random.default_rng(8), 70, 14
    noise, d = rng.normal(0, 2.2, n), np.zeros(n)
    for t in range(1, n):
        d[t] = .7 * d[t - 1] + noise[t]
    y = 100 + np.cumsum(d)
    gap = np.diff(y)
    model = arima.fit(y, (1, 1, 0, 0, 0, 0), 1, False)
    phi = -arima.polynomials(model["raw"], model["order"], 1)[0][1]
    future = arima.forecast(y, model, ahead)
    move = np.diff(np.r_[y[-1], future])
    low, high = np.quantile(arima.forecast(y, model, ahead, np.random.default_rng(0), 3000), [.1, .9], axis=1)
    x, z = np.arange(n), np.arange(n, n + ahead)

    def level(fig, p, spot=WIDE, end=n):
        ax = fig.add_axes(spot)
        k = max(2, int(ease(p) * n))
        ax.plot(x[:k], y[:k], color=ds.SUB, lw=2.5, marker="o", ms=4)
        ax.set(xlim=(-1, end), ylim=(min(y.min(), low.min()) - 4, max(y.max(), high.max()) + 4), xlabel="日")
        ax.set_title("在庫の量（箱）", loc="left", fontsize=16, color=ds.SUB)
        return ax

    def change(fig, p, spot, end=n):
        ax = fig.add_axes(spot)
        k = int(ease(p) * (n - 1))
        ax.bar(x[1:k + 1], gap[:k], color=ds.BLUE, width=.8)
        ax.axhline(0, color=ds.SUB, lw=1)
        ax.set(xlim=(-1, end), ylim=(-abs(gap).max() * 1.1, abs(gap).max() * 1.1), xlabel="日")
        ax.set_title("前の日との差（箱）", loc="left", fontsize=16, color=ds.SUB)
        return ax

    def first(fig, p):
        level(fig, p)

    def second(fig, p):
        level(fig, 1, LEFT)
        change(fig, p, RIGHT)

    def lagged(fig, p):
        ax = fig.add_axes([.07, .24, .40, .58])
        k = int(part(p, 0, .6) * (n - 2))
        ax.scatter(gap[:-1][:k], gap[1:][:k], s=50, color=ds.BLUE, lw=0)
        top = abs(gap).max() * 1.1
        if p > .6:
            u = np.array([-top, top]) * part(p, .6, 1)
            ax.plot(u, phi * u, color=ds.ORANGE, lw=4)
        ax.set(xlim=(-top, top), ylim=(-top, top), xlabel="前の日の差", ylabel="その日の差")
        ax = fig.add_axes(RIGHT)
        h = np.arange(8)
        ax.bar(h, 5 * phi ** h * part(p, .5, 1), color=[ds.SUB, *[ds.ORANGE] * 7], width=.65)
        ax.set(ylim=(0, 5.5))
        ax.set_xticks(h, ["今日", *(f"{i}日後" for i in h[1:])], fontsize=13)
        ax.set_title("今日の差が+5箱なら、この先の差は", loc="left", fontsize=16, color=ds.SUB)
        ax.grid(axis="x", visible=False)

    def back(fig, p):
        ax = level(fig, 1, end=n + ahead)
        ax.axvspan(n - .5, n + ahead, color="#f5f5f5", lw=0, zorder=0)
        k = max(1, int(part(p, 0, .7) * ahead))
        if p > .75:
            ax.fill_between(z, low, high, color="#9dc8f7", alpha=.75 * part(p, .75, 1), lw=0)
        ax.plot(z[:k], future[:k], color=ds.ORANGE, lw=4, marker="s", ms=6)

    assert np.allclose(move[1:], phi * move[:-1])
    m = Movie(path)
    m.scene("1. 決まった高さを持たないデータ", "在庫の量のように、上がったり下がったりしながら、戻る高さが決まっていない動きです。\nこのままでは、平均を使った予測ができません。", first, 3, 3.5)
    m.scene("2. 前の日との差を取ると、落ち着く", "差に直すと、0の周りを行き来する動きになりました。これが、ARIMAの「I」の部分です。", second, 3.5, 3)
    m.scene("3. 差の動きに、続きやすさを見つける", f"増えた日の翌日は、また増えやすいようです。直線の傾きは{phi:.2f}です。\n今日の動きが、毎日{phi:.2f}倍になりながら残ると考えます。これが「AR」の部分です。", lagged, 4, 5)
    m.scene("4. 差を足し戻すと、予測になる", "予測した差を、最後の値に順に足していきます。青い帯は、8割が入ると見込まれる範囲です。\n先へ行くほど、外れが積み重なって広がります。", back, 4, 4.5, poster=True)
    return m.close()


def shocks(path):
    """1回の予想外が、その後にどう残るか。"""
    n, at = 24, 5
    ar = np.r_[np.zeros(at), 10 * .75 ** np.arange(n - at)]
    ma = np.zeros(n)
    ma[at], ma[at + 1] = 10, 6
    walk = np.r_[np.zeros(at), np.full(n - at, 10.)]

    def bars(fig, spot, values, title, k, color):
        ax = fig.add_axes(spot)
        ax.bar(np.arange(k), values[:k], color=[ds.SUB if i == at else color for i in range(k)], width=.7)
        ax.set(xlim=(-1, n), ylim=(0, 11.5), xlabel="日")
        ax.set_title(title, loc="left", fontsize=16, color=ds.SUB)

    def grow(values, title, color):
        return lambda fig, p: bars(fig, WIDE, values, title, max(1, int(ease(p) * n)), color)

    def three(fig, p):
        k = max(1, int(ease(p) * n))
        for i, (v, t, c) in enumerate(((ar, "AR：しだいに薄れる", ds.BLUE), (walk, "I：ずっと残る", ds.ORANGE), (ma, "MA：短期間で消える", ds.AQUA))):
            bars(fig, [.05 + .32 * i, .24, .28, .56], v, t, k, c)

    # 実際のデータで、型を情報量規準で選ぶ
    e = np.random.default_rng(2).normal(0, 1, 301)
    y = np.zeros(301)
    for t in range(1, 301):
        y[t] = .7 * y[t - 1] + e[t] + .4 * e[t - 1]
    y = y[1:]
    names = [(1, 0), (0, 1), (2, 0), (1, 1), (2, 1), (2, 2)]
    score = np.array([arima.fit(y, (p, 0, q, 0, 0, 0), 1, True)["aicc"] for p, q in names])
    gap, best = score - score.min(), int(score.argmin())

    def choose(fig, p):
        ax = fig.add_axes(WIDE)
        ax.bar(range(len(names)), gap * ease(p), color=[ds.ORANGE if i == best else "#a8a8a8" for i in range(len(names))], width=.6)
        for i, g in enumerate(gap):
            if p >= 1:
                ax.text(i, g + gap.max() * .02, "最も良い" if i == best else f"+{g:.1f}", ha="center", fontsize=15)
        ax.set(ylim=(0, gap.max() * 1.12))
        ax.set_xticks(range(len(names)), [f"AR {a}・MA {b}" for a, b in names])
        ax.set_title("最も良い型とのAICcの差（小さいほど良い）", loc="left", fontsize=16, color=ds.SUB)
        ax.grid(axis="x", visible=False)

    m = Movie(path)
    m.scene("1. 予想外の出来事は、その後にどう残るか", "黒い棒の日に、予想より10多くなったとします。\nAR（自己回帰）では、前の値を引き継ぐため、影響が少しずつ薄れながら続きます。", grow(ar, "いつもの高さとの差", ds.BLUE), 3.5, 4)
    m.scene("2. MA（移動平均）は、短期間で消える", "「前回の外れ」を次の予測に反映する部品です。この例では翌日までで終わり、その後には残りません。", grow(ma, "いつもの高さとの差", ds.AQUA), 3.5, 3.5)
    m.scene("3. 3つの残り方を組み合わせる", "差を取る「I」では、影響がそのままずっと残ります。\nARIMAは、この3つを組み合わせて、データの動きに合う残り方を作ります。", three, 3, 5, poster=True)
    m.scene("4. 組み合わせは、データで選ぶ", f"当てはまりの良さから、部品の多さの分を差し引いた点数（AICc）で比べます。\nこの例では「AR {names[best][0]}・MA {names[best][1]}」が選ばれました。", choose, 2, 5)
    return m.close()


if __name__ == "__main__":
    build({"steps": steps, "shocks": shocks}, Path(__file__).resolve().parents[1] / "assets")
