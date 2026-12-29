"""Holt-Winters法の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py          （全て）
    python make_videos.py parts    （1本だけ）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

import numpy as np  # noqa: E402

LEFT, RIGHT, MIDDLE = [0.07, 0.24, 0.40, 0.58], [0.56, 0.24, 0.40, 0.58], [0.25, 0.20, 0.50, 0.65]

WIDE = [0.07, 0.24, 0.89, 0.58]
WEEK = np.array([-9, -7, -5, 0, 6, 11, 4.])


def sales(n, seed=3):
    """ゆるやかに増え、週の周期を持つ売上。"""
    return 60 + .35 * np.arange(n) + np.tile(WEEK, n // 7 + 1)[:n] + np.random.default_rng(seed).normal(0, 2, n)


def track(y, alpha, beta=0.1, gamma=0.1, phi=0.98):
    """水準・傾向・周期を1時点ずつ更新し、全ての途中経過を返す。"""
    season = y[:14].reshape(2, 7).mean(0) - y[:14].mean()
    level, drift, out = y[:7].mean(), (y[7:14].mean() - y[:7].mean()) / 7, []
    level -= 3 * drift
    for i, v in enumerate(y):
        base = level + phi * drift
        guess, error = base + season[i % 7], v - base - season[i % 7]
        level, drift = base + alpha * error, phi * drift + alpha * beta * error
        season = season.copy()
        season[i % 7] += gamma * (1 - alpha) * error
        out.append((guess, level, drift, season))
    return out


def ahead(state, i, steps, phi=0.98):
    """i番目の時点を見終えた状態から、steps先までを予測する。"""
    _, level, drift, season = state
    h = np.arange(1, steps + 1)
    return level + np.cumsum(phi ** h) * drift + season[(i + h) % 7]


def style(ax, n, low, high, title=None):
    ax.set(xlim=(-1, n), ylim=(low, high), xlabel="日")
    if title:
        ax.set_title(title, loc="left", fontsize=16, color=ds.SUB)


def parts(path):
    n, steps = 56, 14
    y = sales(n)
    states = track(y, .2)
    level = np.array([s[1] for s in states])
    future = ahead(states[-1], n - 1, steps)
    x, low, high = np.arange(n), y.min() - 6, future.max() + 6

    def raw(fig, p):
        ax = fig.add_axes(WIDE)
        ax.plot(x, y, color=ds.SUB, lw=2, marker="o", ms=5)
        style(ax, n + steps, low, high, "1日の売上（万円）")
        return ax

    def levels(fig, p):
        ax = raw(fig, p)
        k = max(2, int(ease(p) * n))
        ax.plot(x[:k], level[:k], color=ds.BLUE, lw=4)
        if p >= 1:
            ax.text(n + .5, level[-1], "水準", fontsize=17, va="center")

    def seasons(fig, p):
        ax = fig.add_axes([0.07, 0.24, 0.52, 0.58])
        ax.plot(x, y - level, color=ds.SUB, lw=2, marker="o", ms=5)
        ax.axhline(0, color=ds.BLUE, lw=3)
        style(ax, n, -17, 19, "水準からの差")
        ax = fig.add_axes([0.66, 0.24, 0.30, 0.58])
        ax.bar(range(7), states[-1][3] * ease(p), color=ds.ORANGE, width=.7)
        ax.axhline(0, color=ds.SUB, lw=1)
        ax.set(ylim=(-17, 19))
        ax.set_xticks(range(7), list("月火水木金土日"))
        ax.set_title("曜日ごとの上下", loc="left", fontsize=16, color=ds.SUB)

    def extend(fig, p, add):
        ax = raw(fig, p)
        ax.plot(x, level, color=ds.BLUE, lw=4)
        k = max(1, int(ease(p) * steps))
        season = states[-1][3][(n + np.arange(steps)) % 7]
        line = future if add else future - season
        ax.axvspan(n - .5, n + steps, color="#f5f5f5", lw=0, zorder=0)
        if add:
            ax.plot(np.arange(n, n + steps), future - season, color=ds.BLUE, lw=2, ls=":")
        ax.plot(np.arange(n, n + k), line[:k], color=ds.ORANGE if add else ds.BLUE, lw=4, marker="s" if add else None, ms=7)

    m = Movie(path)
    m.scene("1. この先2週間の売上を知りたい", "8週間分の売上です。曜日で上下しながら、少しずつ増えています。", raw, 0.1, 3.5)
    m.scene("2. 上下をならした「水準」を追いかける", "日々の上下をならした、おおよその高さです。毎日、新しい値を見るたびに少しずつ直します。", levels, 5, 2)
    m.scene("3. 水準からの差に、「周期」が現れる", "水準を引くと、同じ曜日が同じように上下しています。これも新しい値を見るたびに直します。", seasons, 3, 3)
    m.scene("4. 水準の増え方が「傾向」", "これまでの増え方で、水準を先へ延ばします。いつまでも増え続けると考えるのは危ういため、\n先へ行くほど、増え方を少しずつ弱めます。", lambda f, p: extend(f, p, False), 2.5, 4)
    m.scene("5. 周期を足し戻すと、予測になる", "水準・傾向・周期の3つに分けて追いかけ、最後に足し合わせるのがHolt-Winters法です。", lambda f, p: extend(f, p, True), 3.5, 4.5, poster=True)
    return m.close()


def weights(path):
    rng = np.random.default_rng(5)
    n = 60
    y = np.r_[np.full(30, 50.), np.full(30, 70.)] + rng.normal(0, 3.5, n)
    x = np.arange(n)

    def smooth(alpha):
        out, level = [], y[:5].mean()
        for v in y:
            level += alpha * (v - level)
            out.append(level)
        return np.array(out)
    lines = {a: smooth(a) for a in (.05, .3, .9)}

    def bars(fig, p):
        for k, a in enumerate((.1, .5)):
            ax = fig.add_axes([0.07 + .47 * k, 0.24, 0.42, 0.55])
            w = a * (1 - a) ** np.arange(20)
            ax.bar(-np.arange(20), w * ease(p), color=ds.BLUE, width=.75)
            ax.set(ylim=(0, .55), xlabel="何日前の値か")
            ax.set_xticks([0, -5, -10, -15], ["最新", "5", "10", "15"])
            ax.set_title(f"重み {a}：" + ("ゆっくり忘れる" if a == .1 else "すぐに忘れる"), loc="left", fontsize=16, color=ds.SUB)

    def follow(alpha):
        def draw(fig, p):
            ax = fig.add_axes(WIDE)
            ax.plot(x, y, color="#9a9a9a", lw=1.5, marker="o", ms=5)
            k = max(2, int(ease(p) * n))
            ax.plot(x[:k], lines[alpha][:k], color=ds.BLUE, lw=4)
            style(ax, n, 38, 82, f"重み {alpha}")
        return draw

    m = Movie(path)
    m.scene("1. 新しい値ほど、重く見る", "棒の高さが、水準を決めるときの各日の重みです。\n古いほど軽くなり、軽くなる速さを1つの数で決めます。", bars, 2.5, 4)
    m.scene("2. 重みが小さいと、変化に遅れる", "途中で売上が20増えたデータです。なめらかですが、新しい高さになかなか追いつきません。", follow(.05), 4, 2.5)
    m.scene("3. 重みが大きいと、偶然に振り回される", "すぐに追いつきますが、日々の偶然の上下までそのまま追いかけてしまいます。", follow(.9), 4, 2.5)
    m.scene("4. ちょうどよい重みを、データで選ぶ", "過去の各時点で「次の値」を当てさせ、誤差が最も小さくなる重みを選びます。\n水準・傾向・周期のそれぞれに重みがあり、このスキルでは自動で決まります。", follow(.3), 4, 4.5, poster=True)
    return m.close()


def backtest(path):
    n, steps = 84, 7
    y = sales(n, 8)
    states = track(y, .2)
    origins = [n - steps * k for k in range(5, 0, -1)]
    guess = {o: ahead(states[o - 1], o - 1, steps) for o in origins}
    naive = {o: y[o - 7:o] for o in origins}
    mae = lambda table: [float(np.abs(table[o] - y[o:o + steps]).mean()) for o in origins]  # noqa: E731
    ours, base = mae(guess), mae(naive)
    wins = sum(a < b for a, b in zip(ours, base))
    assert np.mean(ours) < np.mean(base)
    first, x = 28, np.arange(n)

    # 幅: 1日先の誤差を引き直し、多数の道筋を作る
    rng, errors = np.random.default_rng(0), np.array([y[i] - states[i][0] for i in range(14, n)])
    ways = []
    for _ in range(400):
        _, level, drift, season = states[-1]
        season, way = season.copy(), []
        for h in range(14):
            miss, lift = rng.choice(errors), level + .98 * drift
            way.append(lift + season[(n + h) % 7] + miss)
            level, drift = lift + .2 * miss, .98 * drift + .02 * miss
            season[(n + h) % 7] += .08 * miss
        ways.append(way)
    ways = np.array(ways)
    low, high = np.quantile(ways, [.1, .9], axis=0)

    def frame(fig, end=n):
        ax = fig.add_axes(WIDE)
        ax.set(xlim=(first - 1, end), ylim=(y[first:].min() - 6, max(y.max(), high.max()) + 6), xlabel="日")
        ax.set_title("1日の売上（万円）", loc="left", fontsize=16, color=ds.SUB)
        return ax

    def one(fig, p):
        ax, o = frame(fig), origins[0]
        ax.plot(x[first:o], y[first:o], color=ds.SUB, lw=2, marker="o", ms=5)
        ax.axvspan(o - .5, n, color="#f0f0f0", lw=0, zorder=0)
        ax.text(o + .3, ax.get_ylim()[1] - 3, "この先は隠しておく", fontsize=16, va="top")
        k = int(part(p, .2, .9) * steps)
        ax.plot(np.arange(o, o + k), guess[o][:k], color=ds.ORANGE, lw=4, marker="s", ms=7)

    def many(fig, p):
        ax = frame(fig)
        k = min(len(origins) - 1, int(p * len(origins)))
        end = origins[k] + steps
        ax.plot(x[first:end], y[first:end], color=ds.SUB, lw=2, marker="o", ms=5)
        for o in origins[:k + 1]:
            ax.plot(np.arange(o, o + steps), guess[o], color=ds.ORANGE, lw=4, marker="s", ms=7)
            ax.axvline(o - .5, color="#bbbbbb", lw=1, ls=":")

    def rival(fig, p):
        ax = fig.add_axes(WIDE)
        at = np.arange(len(origins))
        ax.bar(at - .2, np.array(ours) * ease(p), width=.36, color=ds.ORANGE, label="Holt-Winters法")
        ax.bar(at + .2, np.array(base) * ease(p), width=.36, color="#a8a8a8", label="先週の値をそのまま使う")
        ax.set(ylim=(0, max(base + ours) * 1.15))
        ax.set_xticks(at, [f"{k + 1}回目" for k in at])
        ax.set_title("平均的なずれ（万円）", loc="left", fontsize=16, color=ds.SUB)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False, fontsize=15)
        ax.grid(axis="x", visible=False)

    def band(fig, p):
        ax = frame(fig, n + 14)
        ax.plot(x[first:], y[first:], color=ds.SUB, lw=2, marker="o", ms=5)
        z, k = np.arange(n, n + 14), int(part(p, 0, .6) * 25)
        for way in ways[:k]:
            ax.plot(z, way, color=ds.BLUE, lw=1, alpha=.25)
        if p > .7:
            ax.fill_between(z, low, high, color="#9dc8f7", alpha=.75, lw=0, zorder=2)
            ax.plot(z, ahead(states[-1], n - 1, 14), color=ds.BLUE, lw=4, zorder=3)

    m = Movie(path)
    m.scene("1. 過去に立って、先を予測してみる", "ある日より後のデータを隠し、それまでのデータだけで7日先まで予測します。", one, 3.5, 2.5)
    m.scene("2. 立つ日をずらして、何度も試す", "隠していた実際の値と見比べます。1回だけでは、たまたま当たったのかが分かりません。", many, 7, 2.5)
    m.scene("3. 単純な予測と比べる", f"「先週の値をそのまま使う」より良くなければ、この手法を使う意味がありません。\nこの例では5回のうち{wins}回で勝ちました。", rival, 2, 5)
    m.scene("4. 外れる幅も一緒に示す", "過去の外れ方を混ぜた「ありえる未来」をたくさん作り、その8割が入る範囲を青い帯で示します。\nこれまでと同じ動きが続く場合の幅で、突然の出来事は含みません。", band, 4, 5.5, poster=True)
    return m.close()


if __name__ == "__main__":
    build({"parts": parts, "weights": weights, "backtest": backtest}, Path(__file__).resolve().parents[1] / "assets")
