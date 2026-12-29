"""動的計画法の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py          （全て）
    python make_videos.py backward    （1本だけ）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
import decisions as dc  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

import numpy as np  # noqa: E402

LEFT, RIGHT, WIDE = [0.07, 0.24, 0.40, 0.58], [0.56, 0.24, 0.40, 0.58], [0.07, 0.24, 0.89, 0.58]


def backward(path):
    """段ごとに3つの町がある道。ゴール側から、最短の時間を決めていく。"""
    layers = 5
    rng = np.random.default_rng(12)
    cost = rng.integers(2, 10, (layers - 1, 3, 3))
    enter, leave = rng.integers(2, 10, 3), rng.integers(2, 10, 3)
    spot = {(t, i): (t + 1, 2 - i) for t in range(layers) for i in range(3)} | {"S": (0, 1), "G": (layers + 1, 1)}
    edges = {("S", (0, i)): enter[i] for i in range(3)} | {((layers - 1, i), "G"): leave[i] for i in range(3)}
    edges |= {((t, i), (t + 1, j)): cost[t, i, j] for t in range(layers - 1) for i in range(3) for j in range(3)}
    order = [(t, i) for t in range(layers - 1, -1, -1) for i in range(3)] + ["S"]
    value, step = {"G": 0}, {}
    for a in order:
        value[a], step[a] = min(((w + value[b], b) for (c, b), w in edges.items() if c == a), key=lambda v: v[0])
    ways = 3 ** layers
    route = ["S"]
    while route[-1] != "G":
        route.append(step[route[-1]])
    import itertools
    walks = [["S", *((t, i) for t, i in enumerate(w)), "G"] for w in itertools.product(range(3), repeat=layers)]
    assert min(sum(edges[e] for e in zip(w, w[1:])) for w in walks) == value["S"]
    # 目先の近さだけで進んだ場合
    near = ["S"]
    while near[-1] != "G":
        near.append(min(((w, b) for (c, b), w in edges.items() if c == near[-1]), key=lambda v: v[0])[1])
    greedy = sum(edges[e] for e in zip(near, near[1:]))
    assert greedy > value["S"]

    def city(fig, done=(), bold=(), color=ds.ORANGE, pale=True, words=True):
        ax = fig.add_axes([.04, .17, .92, .70])
        ax.set(xlim=(-.4, layers + 1.4), ylim=(-.5, 2.6))
        ax.axis("off")
        hot = {(a, b) for a, b in zip(bold, bold[1:])}
        for (a, b), w in edges.items():
            (x, y), (u, v) = spot[a], spot[b]
            on = (a, b) in hot
            ax.plot([x, u], [y, v], color=color if on else "#d0d0d0", lw=6 if on else 1.6, zorder=2 if on else 1)
            if words:
                r = .27
                ax.text(x + (u - x) * r, y + (v - y) * r, str(w), fontsize=12, color=ds.SUB, ha="center", va="center",
                        bbox=dict(fc="#fcfcfc", ec="none", pad=.6), zorder=3)
        for a, (x, y) in spot.items():
            known = a in done or a == "G" and done
            ax.scatter(x, y, s=1500, color=ds.BLUE if known else "#ececec", edgecolor="#fcfcfc", lw=2, zorder=4)
            text = {"S": "出発", "G": "着"}.get(a, "") if not known else str(value[a])
            ax.text(x, y, text, ha="center", va="center", fontsize=17, color="white" if known else ds.INK, zorder=5)
        return ax

    def one(fig, p):
        k = min(len(walks) - 1, int(p * 40) * 6)
        city(fig, bold=walks[k], color="#9a9a9a")
        fig.text(.95, .925, f"{k + 1}通りめ / {ways}通り", ha="right", va="center", fontsize=20, color=ds.SUB)

    def two(fig, p):
        done = order[:3]
        a = (layers - 2, 1)
        city(fig, done=done, bold=[a, step[a]] if p > .5 else ())
        found = sorted(((w + value[b], w, value[b]) for (c, b), w in edges.items() if c == a))
        text = "真ん中の町から着まで： " + "　".join(f"{w} + {v} = {s}" for s, w, v in found)
        fig.text(.95, .925, text, ha="right", va="center", fontsize=17, color=ds.ORANGE)

    def three(fig, p):
        city(fig, done=order[:3 + int(ease(p) * (len(order) - 3))])

    def four(fig, p):
        k = 1 + int(ease(p) * (len(route) - 1))
        city(fig, done=order, bold=route[:k])
        fig.text(.95, .925, f"最短 {value['S']}分（近い町へ進むだけなら {greedy}分）", ha="right", va="center", fontsize=19, color=ds.ORANGE)

    m = Movie(path)
    m.scene("1. いちばん早く着く道はどれか", f"線の数字は、かかる時間（分）です。町を1つずつ通る行き方は{ways}通りあります。\n段が増えるたびに3倍になるため、全部を試すやり方はすぐに行き詰まります。", one, 4, 3.5)
    m.scene("2. ゴールの手前から考える", "青い数字は、その町から着くまでの最短時間です。1つ手前の町は、\n「次の町までの時間 + 次の町の青い数字」が最も小さい道を選ぶだけで決まります。", two, 3, 5.5)
    m.scene("3. 決まった答えを、使い回す", f"先のことを計算し直さず、青い数字を足すだけです。\n調べる線は{len(edges)}本で済み、全{ways}通りを試したのと同じ答えになります。", three, 4.5, 4)
    m.scene("4. あとは、最も良い道をたどる", "どこにいても、次に進む町が決まっています。途中で道を外れても、その町から続けられます。", four, 3.5, 4.5, poster=True)
    return m.close()


def stock(path):
    """発注計画を実際に解き、状態と、決め方の表を示す。"""
    import pandas as pd

    demand = [30, 45, 20, 60, 35, 50, 25, 40]
    n = len(demand)
    args = dc.arguments("").parse_args(["x", "--out", "x", "--order-cost", "120", "--hold-cost", "1", "--short-cost", "8", "--lot", "10", "--capacity", "160"])
    plan = dc.Inventory(pd.DataFrame({"需要": demand}), args)
    # 10個きざみの全ての在庫について、最善の行動を求める
    best, rows = {}, np.arange(0, 161, 10)
    for t in range(n - 1, -1, -1):
        for left in range(0, 161, 5):
            s = (t, float(left))
            best[s] = max(((r + best.get(q, (0.0, 0))[0], a) for a in plan.actions(s) for _, q, r in plan.step(s, a)), key=lambda v: v[0])
    assert abs(best[plan.start()][0] - dc.exact(plan, 10 ** 6)[0][plan.start()][0]) < 1e-9
    table = np.array([[best[(t, float(v))][1] for t in range(n)] for v in rows])
    each = -dc.follow(plan, plan.rules["毎期、その期の分だけ発注"])
    total = -best[plan.start()][0]
    s, trace = plan.start(), []
    while plan.actions(s):
        a = best[s][1]
        trace.append((s[1], a))
        s = plan.step(s, a)[0][1]

    def bars(fig, orders, k, title, spot=WIDE):
        ax = fig.add_axes(spot)
        at = np.arange(n)
        ax.bar(at[:k], orders[:k], color=ds.BLUE, width=.55, label="発注")
        ax.plot(at, demand, color=ds.ORANGE, lw=3, marker="o", ms=8, label="需要")
        ax.set(xlim=(-.6, n - .4), ylim=(0, 172))
        ax.set_xticks(at, [f"{i + 1}週" for i in at])
        ax.set_title(title, loc="left", fontsize=16, color=ds.SUB)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False, fontsize=15)
        ax.grid(axis="x", visible=False)

    weekly, s = [], plan.start()
    while plan.actions(s):
        a = plan.rules["毎期、その期の分だけ発注"](s)
        weekly.append(a)
        s = plan.step(s, a)[0][1]

    def one(fig, p):
        bars(fig, weekly, 1 + int(ease(p) * (n - 1)), f"毎週、その週の分だけ発注した場合（個）  費用 {each:.0f}")

    def grid(fig, columns, marks=0):
        ax = fig.add_axes([.10, .24, .84, .58])
        shown = np.where(np.arange(n) >= n - columns, table, np.nan)
        ax.imshow(shown, aspect="auto", origin="lower", cmap="Blues", vmin=-20, vmax=190, extent=(-.5, n - .5, -5, 165))
        for t in range(n - columns, n):
            for v, row in zip(rows, table):
                if v % 20 == 0:
                    ax.text(t, v, f"{row[t]:.0f}" if row[t] else "・", ha="center", va="center", fontsize=13, color="white" if row[t] > 100 else ds.INK)
        for t, (left, _) in enumerate(trace[:marks]):
            ax.scatter(t, left, s=620, facecolor="none", edgecolor=ds.ORANGE, lw=4, zorder=5, clip_on=False)
        if marks > 1:
            ax.plot(range(marks), [v for v, _ in trace[:marks]], color=ds.ORANGE, lw=2.5, zorder=4)
        ax.set_xticks(range(n), [f"{i + 1}週" for i in range(n)])
        ax.set(ylabel="週の初めの在庫", ylim=(-14, 165))
        ax.set_title("発注する数（・は発注しない）", loc="left", fontsize=16, color=ds.SUB)
        ax.grid(False)

    m = Movie(path)
    m.scene("1. 発注のたびに、固定費がかかる", "発注1回に120、1個を翌週に持ち越すと1の費用がかかります。\n毎週発注すると固定費がかさみ、まとめすぎると在庫の費用が増えます。", one, 3, 4.5)
    m.scene("2. 「今の在庫」さえ分かれば、過去は忘れてよい", "これまでどう発注してきたかは、この先の費用に影響しません。効くのは今の在庫だけです。\nこのように、先を決めるのに必要な情報だけをまとめたものを「状態」と呼びます。", lambda f, p: grid(f, 1), .1, 6.5)
    m.scene("3. 最後の週から順に、表を埋める", "週と在庫の全ての組み合わせについて、最も安くなる発注の数を決めていきます。\n翌週の答えがもう出ているので、1マスの計算はすぐに終わります。", lambda f, p: grid(f, 1 + int(ease(p) * (n - 1))), 4.5, 4)
    m.scene("4. 在庫に合うマスを、たどるだけ", f"1週めは在庫0のマスから始めます。費用は{total:.0f}で、毎週発注する場合の{each:.0f}より{1 - total / each:.0%}減りました。\n在庫が予定とずれても、そのときの在庫のマスを見れば、次の発注が分かります。", lambda f, p: grid(f, n, 1 + int(ease(p) * (n - 1))), 4, 5.5, poster=True)
    return m.close()


if __name__ == "__main__":
    build({"backward": backward, "stock": stock}, Path(__file__).resolve().parents[1] / "assets")
