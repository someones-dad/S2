"""モンテカルロ木探索の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py          （全て）
    python make_videos.py search    （1本だけ）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
import decisions as dc  # noqa: E402
import solve  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

import numpy as np  # noqa: E402

LEFT, RIGHT, WIDE = [0.07, 0.24, 0.40, 0.58], [0.56, 0.24, 0.40, 0.58], [0.07, 0.24, 0.89, 0.58]
STONES = 6


class Stones(dc.Problem):
    """石取りゲーム。1〜3個ずつ取り、最後の1個を取ったほうが勝ち。"""
    game = True

    def start(self):
        return (STONES, 0)

    def player(self, s):
        return s[1]

    def actions(self, s):
        return [k for k in (1, 2, 3) if k <= s[0]]

    def step(self, s, k):
        left = s[0] - k
        return [(1.0, (left, 1 - s[1]), (1 if s[1] == 0 else 0) if left == 0 else 0)]


def search(path):
    """石取りゲームで、1回の試行の4つの段階と、試行が良い手に集まる様子を示す。"""
    game = Stones()
    exact = dc.exact(game, 1000)[0]
    assert exact[game.start()] == (1.0, 2)  # 2個取って4個残すのが必勝
    run, history = solve.Search(game, 1.2, 3), []
    for _ in range(400):
        run.run(game.start())
        history.append({a: tuple(v[:2]) for a, v in run.nodes[game.start()].items()})

    # 4つの段階を見せるための小さな木。値は、最初の12回の試行の本物の結果
    small = solve.Search(game, 1.2, 3)
    for _ in range(12):
        small.run(game.start())
    root = small.nodes[game.start()]
    pick = small.choose(game.start())
    left = STONES - pick
    child = small.nodes.get((left, 1), {})

    def node(ax, x, y, text, color="#ececec", ink=ds.INK, size=5200):
        ax.scatter(x, y, s=size, color=color, edgecolor="#fcfcfc", lw=2, zorder=4)
        ax.text(x, y, text, ha="center", va="center", fontsize=14, color=ink, zorder=5, linespacing=1.3)

    def tree(fig, p, phase):
        ax = fig.add_axes([.04, .17, .92, .70])
        ax.set(xlim=(0, 10), ylim=(-.35, 3.45))
        ax.axis("off")
        where = {1: 2.0, 2: 5.0, 3: 8.0}
        px = where[pick]
        moves = game.actions((left, 1))
        spread = {k: px + (i - (len(moves) - 1) / 2) * 1.35 for i, k in enumerate(moves)}
        target = small.choose((left, 1)) if child else moves[0]
        hot = ds.ORANGE
        for a, x in where.items():
            on = phase == 0 and a == pick and p > .4 or phase in (1, 2, 3) and a == pick
            ax.plot([5, x], [3, 2], color=hot if on else "#cfcfcf", lw=6 if on else 2, zorder=1)
            ax.text((5 + x) / 2 + (.28 if x >= 5 else -.28), 2.55, f"{a}個", fontsize=15, ha="center", va="center", color=ds.SUB)
            n, w = root[a][:2]
            if phase == 3 and a == pick and p > .5:
                n, w = n + 1, w + 1
            node(ax, x, 2, f"残り{STONES - a}\n{w:.0f}勝/{n}回", color="#fbd3bb" if on else "#ececec")
        total = sum(v[0] for v in root.values()) + (phase == 3 and p > .75)
        node(ax, 5, 3, f"残り{STONES}\n{total}回", color="#fbd3bb" if phase in (0, 3) else "#ececec")
        if phase >= 1:
            x = spread[target]
            ax.plot([px, x], [2, 1], color=hot, lw=6, zorder=1, alpha=part(p, 0, .6) if phase == 1 else 1)
            ax.text((px + x) / 2 + .3, 1.5, f"{target}個", fontsize=15, ha="center", va="center", color=ds.SUB)
            node(ax, x, 1, f"残り{left - target}", color="#fbd3bb")
            if phase >= 2:
                q = part(p, 0, .8) if phase == 2 else 1
                y = np.linspace(1, 1 - .95 * q, 60)
                ax.plot(x + .13 * np.sin((1 - y) * 22), y, color=ds.BLUE, lw=3, ls="-" if phase == 2 else ":", zorder=1)
                if q >= 1:
                    node(ax, x, 0, "先手の\n勝ち", color=ds.BLUE, ink="white")
        if phase == 3 and p < 1:
            x = spread[target]
            path_ = np.array([[x, 0], [x, 1], [px, 2], [5, 3]], float)
            t = ease(p) * 3
            i = min(2, int(t))
            ax.scatter(*(path_[i] + (path_[i + 1] - path_[i]) * (t - i)), s=260, color=hot, zorder=8)

    def visits(fig, p):
        k = max(0, int(round(np.exp(np.log(400) * ease(p)))) - 1)
        now = history[min(k, 399)]
        for spot, values, title, top in ((LEFT, [now[a][0] for a in (1, 2, 3)], "試した回数", 400),
                                         (RIGHT, [now[a][1] / max(now[a][0], 1) for a in (1, 2, 3)], "先手が勝った割合", 1)):
            ax = fig.add_axes(spot)
            ax.bar(range(3), values, color=[ds.ORANGE if a == 2 else "#a8a8a8" for a in (1, 2, 3)], width=.6)
            for i, v in enumerate(values):
                ax.text(i, v + top * .02, f"{v:.0%}" if top == 1 else f"{v}", ha="center", fontsize=16)
            ax.set(ylim=(0, top * 1.1))
            ax.set_xticks(range(3), ["1個取る", "2個取る", "3個取る"])
            ax.set_title(title, loc="left", fontsize=16, color=ds.SUB)
            ax.grid(axis="x", visible=False)
            if top == 1:
                ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        fig.text(.95, .925, f"{min(k, 399) + 1}回試したところ", ha="right", va="center", fontsize=20, color=ds.ORANGE)

    m = Movie(path)
    m.scene("1. 選ぶ：有望そうな手をたどる", "6個の石から交互に1〜3個を取り、最後の1個を取れば勝ちです。これまでの勝率が高い手と、\nまだあまり試していない手の、両方に目を配って選びます。", lambda f, p: tree(f, p, 0), 2, 5.5)
    m.scene("2. 広げる：まだ見ていない先を1つ足す", "たどった先で、次の手を1つ選んで木に加えます。木は、有望なところから順に伸びていきます。", lambda f, p: tree(f, p, 1), 1.5, 4)
    m.scene("3. 試す：最後まで進めてみる", "その先は、くじ引きなどの簡単な決め方で、勝負がつくまで一気に進めます。\n図は、先手が勝った場合の例です。", lambda f, p: tree(f, p, 2), 2.5, 3.5)
    m.scene("4. 戻す：結果を、通った手に記録する", "通った手の全てに「1回試して、勝った」を足します。\nこの4つの段階を、何百回、何千回と繰り返します。", lambda f, p: tree(f, p, 3), 3, 4)
    share = history[-1][2][0] / 400
    m.scene("5. 良い手に、試す回数が集まっていく", f"「2個取って4個残す」のが必勝の手です。400回のうち{share:.0%}がこの手に集まりました。\n勝ち方を教えなくても、試した結果だけから見つけます。", visits, 5, 5, poster=True)
    return m.close()


def route(path):
    """回る順番を実際に探索し、見つかった最良が良くなっていく様子を示す。"""
    import pandas as pd

    rng = np.random.default_rng(5)
    n = 16
    p0 = rng.uniform(5, 95, (n, 2))
    args = dc.arguments("").parse_args(["x", "--out", "x", "--xy", "x,y"])
    trip = dc.Route(pd.DataFrame({"場所": [f"{i}" for i in range(n)], "x": p0[:, 0], "y": p0[:, 1]}), args)
    greedy, s = [], trip.start()
    while trip.actions(s):
        a = trip.rules["いちばん近い場所へ進む"](s)
        greedy.append(a)
        s = trip.step(s, a)[0][1]
    near = -dc.follow(trip, trip.rules["いちばん近い場所へ進む"])
    # 1手ずつ決めながら探索し、最良が変わるたびに記録する
    run, seen, s, total, chance = solve.Search(trip, None, 1), [], trip.start(), 0.0, []
    lucky, best = np.random.default_rng(1), np.inf
    while trip.actions(s):
        for _ in range(1500):
            run.run(s, total)
            if not seen or -run.best[0] < seen[-1][1] - 1e-9:
                seen.append((run.runs, -run.best[0], [a for _, a in run.best[1]]))
            o = [0, *lucky.permutation(range(1, n))]
            best = min(best, sum(trip.far[a][b] for a, b in zip(o, o[1:] + o[:1])))
            chance.append(best)
        a = run.ranking(s)[0][0]
        run.prefix.append((s, a))
        s, r = run.draw(s, a)
        total += r
    truth = -dc.exact(trip, 10 ** 6)[0][trip.start()][0]
    last, runs = seen[-1][1], run.runs
    assert last < near
    from math import factorial

    def chart(ax, order, color):
        o = [0, *order, 0]
        ax.plot(*p0[o].T, color=color, lw=3.5, zorder=1)
        ax.scatter(*p0.T, s=80, color=ds.SUB, zorder=2)
        ax.scatter(*p0[0], s=240, color=ds.ORANGE, zorder=3)
        ax.set(xlim=(0, 100), ylim=(0, 100))
        ax.set_xticks([])
        ax.set_yticks([])

    def count(fig, p):
        ax = fig.add_axes(WIDE)
        at = np.arange(4, 26)
        k = max(1, int(ease(p) * len(at)))
        ax.bar(at[:k], [float(factorial(i - 1)) for i in at[:k]], color=ds.BLUE, width=.7)
        ax.set(yscale="log", xlim=(3, 26), ylim=(1, 1e25), xlabel="回る場所の数")
        ax.set_title("回る順番の数（目盛り1つで、桁が大きく変わる）", loc="left", fontsize=16, color=ds.SUB)
        ax.axvline(n, color=ds.ORANGE, lw=2, ls="--")
        ax.text(n + .3, 1e23, f"{n}か所なら、約{factorial(n - 1) / 1e12:.1f}兆通り", fontsize=17, va="center", bbox=dict(fc="#fcfcfc", ec="none", pad=2))

    def easy(fig, p):
        ax = fig.add_axes([.25, .17, .5, .69])
        k = max(1, int(ease(p) * (n - 1)))
        chart(ax, [], ds.BLUE)
        o = [0, *greedy[:k], *([0] if k == n - 1 else [])]
        ax.plot(*p0[o].T, color="#8a8a8a", lw=3.5, zorder=1)

    def better(fig, p):
        t = np.exp(np.log(runs) * ease(p))
        now = [v for v in seen if v[0] <= max(t, 1)][-1]
        chart(fig.add_axes([.06, .19, .40, .65]), now[2], ds.BLUE)
        ax = fig.add_axes(RIGHT)
        x = [v[0] for v in seen if v[0] <= t] + [t]
        ax.step(x, [v[1] for v in seen if v[0] <= t] + [now[1]], where="post", color=ds.BLUE, lw=4, label="木探索")
        k = max(1, int(min(t, runs)))
        ax.plot(np.arange(1, k + 1), chance[:k], color="#a8a8a8", lw=3, label="くじ引きだけ")
        ax.axhline(near, color=ds.INK, lw=1.8, ls="--", label="近い場所へ進むだけ")
        ax.set(xscale="log", xlim=(1, runs), ylim=(0, max(chance[0], seen[0][1]) * 1.1), xlabel="試した回数")
        ax.set_title("見つかった最短の長さ", loc="left", fontsize=16, color=ds.SUB)
        ax.legend(loc="lower left", frameon=False, fontsize=15)
        fig.text(.95, .925, f"長さ {now[1]:.0f}", ha="right", va="center", fontsize=22, color=ds.BLUE)

    def bars(fig, p):
        ax = fig.add_axes([.12, .24, .76, .58])
        names = ["くじ引きだけ", "近い場所へ進むだけ", "木探索", "木探索＋仕上げ", "厳密な最短"]
        values = [chance[-1], near, last, done, truth]
        ax.bar(range(5), np.array(values) * ease(p), color=["#a8a8a8", "#a8a8a8", ds.BLUE, ds.BLUE, ds.ORANGE], width=.55)
        for i, v in enumerate(values):
            if p >= 1:
                ax.text(i, v + max(values) * .02, f"{v:.0f}", ha="center", fontsize=17)
        ax.set(ylim=(0, max(values) * 1.12))
        ax.set_xticks(range(5), names)
        ax.set_title("1周の長さ", loc="left", fontsize=16, color=ds.SUB)
        ax.grid(axis="x", visible=False)

    done, gap = -trip.polish(run.best[1])[0], last / truth - 1
    end = f"木探索だけでは、厳密な最短より{gap:.1%}長い道でした。区間の向きを入れ替える仕上げで、" + (
        "\n最短と同じになりました。" if done / truth - 1 < 1e-6 else f"\n差は{done / truth - 1:.1%}になりました。")
    m = Movie(path)
    m.scene("1. 組み合わせが多すぎて、全部は試せない", "全ての場所を回って戻る順番の数です。場所が少し増えるだけで、調べきれない数になります。", count, 3, 3.5)
    m.scene("2. 近い場所へ進むだけでは、遠回りが残る", f"オレンジの出発点から、いつも一番近い場所へ進んだ場合です。\n最後に長い戻り道が残り、長さは{near:.0f}です。", easy, 3.5, 3)
    m.scene("3. 試しながら、良い順番に近づく", "良い結果が出た枝を多く試すため、同じ回数のくじ引きよりも、ずっと早く短い道が見つかります。", better, 6, 4, poster=True)
    m.scene("4. 良い答えだが、最善の保証はない", end + "ただし、この方法だけでは「これより短い道はない」とは言えません。", bars, 2, 5)
    return m.close()


if __name__ == "__main__":
    build({"search": search, "route": route}, Path(__file__).resolve().parents[1] / "assets")
