"""LightGBMの解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py            （全て）
    python make_videos.py boosting   （1本だけ）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

LEFT, RIGHT = [0.07, 0.24, 0.40, 0.58], [0.56, 0.24, 0.40, 0.58]


def sample_1d(seed, n, noise):
    import numpy as np
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 10, n))
    truth = lambda v: 2 * np.sin(v) + np.where(v > 6, 2.0, 0.0)  # noqa: E731
    return x, truth(x) + rng.normal(0, noise, n), truth


def boosting(path):
    lgb = ds.import_lightgbm()
    import numpy as np

    x, y, _ = sample_1d(3, 90, 0.35)
    rate, total = 0.3, 30
    params = {"objective": "regression", "learning_rate": rate, "num_leaves": 4, "min_data_in_leaf": 5,
              "verbose": -1, "num_threads": 1}
    model = lgb.train(params, lgb.Dataset(x[:, None], y), total)
    grid = np.linspace(0, 10, 600)
    # stage[k] は木をk本足した時点の予測。0本のときは平均値
    stage = [np.full(600, y.mean())] + [model.predict(grid[:, None], num_iteration=k) for k in range(1, total + 1)]
    fitted = [np.full(len(y), y.mean())] + [model.predict(x[:, None], num_iteration=k) for k in range(1, total + 1)]
    rmse = [float(np.sqrt(np.mean((y - f) ** 2))) for f in fitted]

    def left(fig, curve=None, residual=0.0, k=0, shown=1.0):
        ax = fig.add_axes(LEFT)
        ax.set(xlim=(0, 10), ylim=(-3.2, 5), xlabel="x", ylabel="y")
        ax.set_title("データと、いまの予測", loc="left", fontsize=16, color=ds.SUB)
        if residual:
            ax.vlines(x, fitted[k], fitted[k] + (y - fitted[k]) * residual, color=ds.AQUA, lw=1.6)
        count = int(len(x) * shown)
        ax.scatter(x[:count], y[:count], s=30, color=ds.SUB, zorder=3, lw=0)
        if curve is not None:
            ax.plot(grid, curve, color=ds.BLUE, lw=3.2, zorder=4)

    def right(fig, k, tree=0.0, show=1.0, title="残差（実際 − 予測）"):
        ax = fig.add_axes(RIGHT)
        ax.set(xlim=(0, 10), ylim=(-4.1, 4.1), xlabel="x")
        ax.set_title(title, loc="left", fontsize=16, color=ds.SUB)
        ax.axhline(0, color=ds.SUB, lw=1)
        r = y - fitted[k]
        ax.scatter(x, r * show, s=30, color=ds.AQUA, lw=0, zorder=3)
        if tree and k < total:
            end = max(2, int(600 * tree))
            ax.plot(grid[:end], ((stage[k + 1] - stage[k]) / rate)[:end], color=ds.ORANGE, lw=3.2, zorder=4)

    m = Movie(path)
    m.scene("1. 点を予測する曲線を作りたい", "灰色の点が実際のデータです。xの値からyを当てる曲線を、これから少しずつ作ります。",
            lambda f, p: left(f, shown=ease(p)), 2, 2.5)
    m.scene("2. まず平均値で予測する", "最初の予測は、全員に同じ値（平均）を答えるだけです。当然、大きく外れます。",
            lambda f, p: left(f, np.where(grid <= 10 * ease(p), stage[0], np.nan)), 1.5, 3)
    m.scene("3. 外れた量（残差）を測る", "緑の線が外れた量です。右の図は、その量だけを取り出したものです。",
            lambda f, p: (left(f, stage[0], part(p, 0, .5)), right(f, 0, show=part(p, .5, 1))), 3, 3)
    m.scene("4. 小さな木で残差を当てる", "オレンジが1本目の木です。yそのものではなく、いま外れている量を予測します。\n木は「xがいくつより大きいか」で分けるため、階段の形になります。",
            lambda f, p: (left(f, stage[0], 1), right(f, 0, tree=ease(p))), 3, 4)
    m.scene("5. 少しだけ足す", f"木の答えに学習率（ここでは{rate}）を掛けて、いまの予測に足します。\n一度に全部は直さず、控えめに直すのがこつです。",
            lambda f, p: (left(f, stage[0] + (stage[1] - stage[0]) * ease(p)), right(f, 0, tree=1)), 2.5, 3.5)

    def repeat(fig, p):
        position = 1 + (total - 1) * p ** 1.6  # 最初はゆっくり、だんだん速く
        k = min(total - 1, int(position))
        blend = position - k
        left(fig, stage[k] + (stage[k + 1] - stage[k]) * blend)
        right(fig, k, tree=1, title="残差と、次に足す木")
        shown = k + (blend >= 1)
        fig.text(0.95, 0.925, f"木 {shown}本  誤差RMSE {rmse[shown]:.2f}", ha="right", va="center", fontsize=20, color=ds.BLUE)

    m.scene("6. 残った誤差に、同じことを繰り返す", "木を足すたびに青い予測がデータに近づき、右の残差は0に集まっていきます。",
            repeat, 12, 2, poster=True)
    m.scene("7. 完成: 多数の小さな木の足し算", f"最終的な予測は「平均 ＋ 学習率 × 木1 ＋ 学習率 × 木2 ＋ …」です。\nこの例では{total}本で、誤差RMSEが{rmse[0]:.2f}から{rmse[-1]:.2f}に減りました。",
            lambda f, p: (left(f, stage[-1]), right(f, total, title="最後に残った残差")), 0.1, 5)
    return m.close()


def histogram(path):
    import numpy as np

    rng = np.random.default_rng(5)
    n, bins = 400, 16
    x = np.sort(rng.gamma(3, 1.4, n))
    g = np.where(x > 5.2, 1.0, -0.65) + rng.normal(0, 0.8, n)
    g -= g.mean()
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, bins - 1)
    total = np.bincount(which, g, bins)
    count = np.bincount(which, minlength=bins)
    left_sum, left_n = np.cumsum(total)[:-1], np.cumsum(count)[:-1]
    gain = left_sum ** 2 / left_n + (total.sum() - left_sum) ** 2 / (n - left_n) - total.sum() ** 2 / n
    best = int(gain.argmax())
    TOP, BOTTOM = [0.07, 0.53, 0.88, 0.31], [0.07, 0.22, 0.88, 0.22]

    def points(ax, alpha=1.0):
        ax.scatter(x, g, s=22, color=ds.SUB, alpha=0.65 * alpha, lw=0)
        ax.axhline(0, color=ds.SUB, lw=1)
        ax.set(ylim=(-3.4, 3.4), xlim=(0, edges[-1] * 1.01), ylabel="残差")

    def candidates(fig, p):
        ax = fig.add_axes([0.07, 0.24, 0.88, 0.58])
        points(ax)
        shown = int((n - 1) * ease(p))
        ax.vlines((x[1:] + x[:-1])[:shown] / 2, -3.4, 3.4, color=ds.ORANGE, lw=0.6, alpha=0.6)
        ax.set_xlabel("特徴量の値")
        fig.text(0.95, 0.925, f"区切りの候補 {shown}か所", ha="right", va="center", fontsize=20, color=ds.ORANGE)

    def binning(fig, p):
        ax = fig.add_axes([0.07, 0.24, 0.88, 0.58])
        points(ax)
        shown = int((bins + 1) * ease(p))
        ax.vlines(edges[:shown], -3.4, 3.4, color=ds.BLUE, lw=2)
        for b in range(0, max(0, shown - 1), 2):
            ax.axvspan(edges[b], edges[b + 1], color=ds.PALE, alpha=0.5, lw=0)
        ax.set_xlabel("特徴量の値（青い線がビンの境界）")
        fig.text(0.95, 0.925, f"候補 {n - 1} → {bins - 1}か所", ha="right", va="center", fontsize=20, color=ds.BLUE)

    def bars(ax, height, split=None):
        colors = [ds.BLUE if split is None or b <= split else ds.AQUA for b in range(len(height))]
        ax.bar(range(len(height)), height, color=colors, width=0.86)
        ax.axhline(0, color=ds.SUB, lw=1)
        ax.set_xlim(-0.7, bins - 0.3)
        ax.set_xticks(range(bins), range(1, bins + 1))
        ax.grid(axis="x", visible=False)

    def aggregate(fig, p):
        ax = fig.add_axes([0.07, 0.24, 0.88, 0.58])
        bars(ax, total * ease(p))
        ax.set(ylim=(total.min() * 1.15, total.max() * 1.15), xlabel="ビンの番号", ylabel="残差の合計")

    def scan(fig, p, done=False):
        s = bins - 2 if done else min(bins - 2, int(p * (bins - 1)))
        cut = best if done else s
        ax = fig.add_axes(TOP)
        bars(ax, total, cut)
        ax.axvline(cut + 0.5, color=ds.ORANGE, lw=3)
        ax.set(ylim=(total.min() * 1.2, total.max() * 1.2), ylabel="残差の合計")
        low = fig.add_axes(BOTTOM)
        low.plot(np.arange(s + 1) + 0.5, gain[:s + 1], color=ds.ORANGE, lw=2.5, marker="o", ms=7)
        low.set(xlim=(-0.7, bins - 0.3), ylim=(0, gain.max() * 1.2), ylabel="改善量")
        low.set_xticks(range(bins), range(1, bins + 1))
        if done:
            low.scatter([best + 0.5], [gain[best]], s=260, facecolor="none", edgecolor=ds.INK, lw=2.5, zorder=5)
        fig.text(0.95, 0.925, f"左 {left_n[cut]}件 / 右 {n - left_n[cut]}件  改善量 {gain[cut]:.0f}", ha="right",
                 va="center", fontsize=20, color=ds.ORANGE)

    # 引き算: 別の特徴量で2つに分けたときの、同じビンの集計
    member = rng.random(n) < 0.35
    small = np.bincount(which[member], g[member], bins)

    def subtract(fig, p):
        for i, (height, title, color) in enumerate(((total, "親（計算済み）", ds.SUB), (small, "件数の少ない子（数える）", ds.BLUE),
                                                    (total - small, "もう一方の子（引き算）", ds.AQUA))):
            ax = fig.add_axes([0.06 + 0.32 * i, 0.27, 0.25, 0.50])
            grow = 1 if i == 0 else part(p, 0.05, 0.45) if i == 1 else part(p, 0.55, 1)
            ax.bar(range(bins), height * grow, color=color, width=0.86)
            ax.axhline(0, color=ds.SUB, lw=1)
            ax.set(ylim=(total.min() * 1.2, total.max() * 1.2), xticks=[], xlabel="ビン")
            ax.set_title(title, fontsize=17, color=ds.INK)
            if i:
                ax.set_yticklabels([])  # 目盛りは左端と共通
                fig.text(0.012 + 0.32 * i, 0.52, "−" if i == 1 else "＝", fontsize=32, va="center")

    m = Movie(path)
    m.scene("1. 普通に探すと、候補が多すぎる", f"{n}件あれば、区切りの候補は{n - 1}か所あります。\n全ての特徴量で全ての候補を試すと、件数が増えるほど時間がかかります。", candidates, 3.5, 3)
    m.scene("2. 値を少数の箱（ビン）に分ける", f"近い値をまとめて箱に入れます。ここでは{bins}箱、LightGBMの初期設定では最大255箱です。\n箱は、件数がほぼ等しくなるように区切っています。", binning, 3, 3.5)
    m.scene("3. 箱ごとに残差を合計する", "データを1回なぞるだけで集計できます。この棒グラフが「ヒストグラム」です。", aggregate, 2, 3)
    m.scene("4. 箱の境目だけを順に試す", "左（青）と右（緑）に分けたとき、予測がどれだけ良くなるかを計算します。\n個々のデータには戻らず、棒の足し算だけで求められます。", scan, 8, 1.5)
    m.scene("5. 改善量が最大の場所で分ける", "山の頂上が、この特徴量での最良の区切りです。\n全ての特徴量で同じことを行い、最も良いものを実際の分岐に採用します。", lambda f, p: scan(f, 1, True), 0.1, 4.5, poster=True)
    m.scene("6. 片方を数えれば、もう片方は引き算", "分けた後の集計は、件数の少ない側だけを数えます。\nもう一方は「親 − 数えた側」で求まるため、計算がさらに減ります。", subtract, 5, 3.5)
    return m.close()


def leafwise(path):
    import numpy as np

    rng = np.random.default_rng(1)
    pts = rng.uniform(0, 1, (900, 2))
    # 右上の隅だけが細かく変化するデータ
    corner = (pts[:, 0] > 0.55) & (pts[:, 1] > 0.5)
    value = np.where(corner, np.sin(pts[:, 0] * 22) + np.cos(pts[:, 1] * 20), 0.15 * pts[:, 0]) + rng.normal(0, 0.12, 900)

    def sse(idx):
        return float(((value[idx] - value[idx].mean()) ** 2).sum()) if len(idx) else 0.0

    def best_split(idx):
        found = (0.0, None)
        for axis in (0, 1):
            order = idx[np.argsort(pts[idx, axis])]
            v, k = value[order], np.arange(1, len(order))
            c = np.cumsum(v)[:-1]
            gains = c ** 2 / k + (v.sum() - c) ** 2 / (len(v) - k) - v.sum() ** 2 / len(v)
            gains[:9], gains[-9:] = -1, -1  # 1つの葉に最低10件
            j = int(gains.argmax())
            if gains[j] > found[0]:
                found = (float(gains[j]), (axis, float(pts[order[j:j + 2], axis].mean())))
        return found

    def node(idx, box, depth, pos):
        gain, cut = best_split(idx)
        return {"idx": idx, "box": box, "depth": depth, "pos": pos, "gain": gain, "cut": cut, "kids": None}

    def grow(leafwise_mode, splits=7):
        root = node(np.arange(900), (0, 1, 0, 1), 0, 0.5)
        leaves, states = [root], []
        nodes = [root]

        def snapshot(last):
            states.append({"leaves": list(leaves), "edges": [(a, k) for a in nodes if a["kids"] for k in a["kids"]],
                           "nodes": list(nodes), "last": last, "sse": sum(sse(a["idx"]) for a in leaves)})
        snapshot(None)
        for _ in range(splits):
            target = max(leaves, key=lambda a: a["gain"]) if leafwise_mode else min(leaves, key=lambda a: (a["depth"], a["pos"]))
            axis, cut = target["cut"]
            low = pts[target["idx"], axis] <= cut
            x0, x1, y0, y1 = target["box"]
            boxes = [(x0, cut, y0, y1), (cut, x1, y0, y1)] if axis == 0 else [(x0, x1, y0, cut), (x0, x1, cut, y1)]
            step = 0.25 / 2 ** target["depth"]
            target["kids"] = [node(target["idx"][mask], box, target["depth"] + 1, target["pos"] + sign * step)
                              for mask, box, sign in ((low, boxes[0], -1), (~low, boxes[1], 1))]
            leaves = [a for a in leaves if a is not target]
            leaves.extend(target["kids"])
            nodes.extend(target["kids"])
            snapshot(target)
        return states

    level, leaf = grow(False), grow(True)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("d", [ds.BLUE, "#efefef", ds.ORANGE])
    deepest = max(a["depth"] for a in leaf[-1]["nodes"])

    def panel(fig, state, x0, title):
        from matplotlib.patches import Rectangle
        fig.text(x0, 0.835, title, fontsize=18, color=ds.INK, va="center")
        ax = fig.add_axes([x0, 0.42, 0.21, 0.373])
        for a in state["leaves"]:
            bx = a["box"]
            ax.add_patch(Rectangle((bx[0], bx[2]), bx[1] - bx[0], bx[3] - bx[2], lw=1.6, edgecolor=ds.INK,
                                   facecolor=cmap(value[a["idx"]].mean() / 4 + 0.5)))
        if state["last"]:
            bx = state["last"]["box"]
            ax.add_patch(Rectangle((bx[0], bx[2]), bx[1] - bx[0], bx[3] - bx[2], lw=4, edgecolor=ds.AQUA, facecolor="none"))
        ax.set(xlim=(-.01, 1.01), ylim=(-.01, 1.01), xticks=[], yticks=[])
        ax.axis("off")
        tree = fig.add_axes([x0 + 0.215, 0.40, 0.215, 0.41])
        # 深い木でも枝が見えるよう、葉を左から等間隔に並べ直す
        order = {id(a): i for i, a in enumerate(sorted(state["leaves"], key=lambda a: a["pos"]))}

        def px(a):
            return order[id(a)] if id(a) in order else (px(a["kids"][0]) + px(a["kids"][1])) / 2
        for a, b in state["edges"]:
            tree.plot([px(a), px(b)], [-a["depth"], -b["depth"]], color="#999999", lw=1.8, zorder=1)
        for a in state["nodes"]:
            is_leaf = id(a) in order
            tree.scatter(px(a), -a["depth"], s=190 if is_leaf else 70, zorder=2, lw=1.2, edgecolor=ds.INK,
                         color=cmap(value[a["idx"]].mean() / 4 + 0.5) if is_leaf else "white")
        tree.set(xlim=(-0.7, max(1, len(state["leaves"]) - 1) + 0.7), ylim=(-deepest - 0.5, 0.5))
        tree.axis("off")
        fig.text(x0, 0.335, f"葉 {len(state['leaves'])}枚", fontsize=18, color=ds.SUB, va="center")

    def error_bar(fig, a, b):
        ax = fig.add_axes([0.17, 0.165, 0.70, 0.12])
        ax.barh([1, 0], [a, b], color=[ds.SUB, ds.BLUE], height=0.62)
        ax.set(xlim=(0, level[0]["sse"] * 1.08), xticks=[])
        ax.set_yticks([1, 0], ["階層順", "葉優先"])
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
        for y, v in ((1, a), (0, b)):
            ax.text(v + level[0]["sse"] * 0.01, y, f"残った誤差 {v:.0f}", va="center", fontsize=15)

    def data(fig, p):
        ax = fig.add_axes([0.30, 0.18, 0.37, 0.66])
        count = int(900 * ease(p))
        ax.scatter(pts[:count, 0], pts[:count, 1], c=value[:count], cmap=cmap, vmin=-2, vmax=2, s=34, lw=0)
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], xlabel="特徴量1", ylabel="特徴量2")

    def step(fig, p):
        k = min(7, int(p * 7) + 1)
        panel(fig, level[k], 0.05, "上の階層から順に分ける（階層順）")
        panel(fig, leaf[k], 0.53, "最も改善する葉を分ける（葉優先）")
        error_bar(fig, level[k]["sse"], leaf[k]["sse"])

    m = Movie(path)
    m.scene("1. 右上だけが複雑なデータ", "色が予測したい値です。左や下はほぼ一定で、右上だけが細かく変化しています。", data, 2.5, 3)
    m.scene("2. 同じ回数だけ分けて比べる", "緑の枠が、いま分けた場所です。左は単純な場所にも分岐を使い、右は複雑な場所に集中します。",
            step, 14, 2)
    m.scene("3. 同じ葉の数なら、葉優先のほうが誤差が小さい", f"どちらも葉は8枚ですが、残った誤差は{level[-1]['sse']:.0f}と{leaf[-1]['sse']:.0f}です。LightGBMは葉優先を使います。\n反面、一部だけ深くなり覚え込みやすいため、葉の数 num_leaves で複雑さを抑えます。",
            lambda f, p: step(f, 1), 0.1, 6, poster=True)
    return m.close()


def early_stopping(path):
    lgb = ds.import_lightgbm()
    import numpy as np

    x, y, truth = sample_1d(8, 150, 1.0)
    rng = np.random.default_rng(2)
    xv = rng.uniform(0, 10, 150)
    yv = truth(xv) + rng.normal(0, 1.0, 150)
    params = {"objective": "regression", "metric": "rmse", "learning_rate": 0.06, "num_leaves": 12,
              "min_data_in_leaf": 2, "min_data_in_bin": 1, "verbose": -1, "num_threads": 1}
    train = lgb.Dataset(x[:, None], y)
    history, total = {}, 300
    model = lgb.train(params, train, total, valid_sets=[train, lgb.Dataset(xv[:, None], yv, reference=train)],
                      valid_names=["train", "valid"], callbacks=[lgb.record_evaluation(history)])
    tr, va = np.array(history["train"]["rmse"]), np.array(history["valid"]["rmse"])
    best = int(va.argmin()) + 1
    grid = np.linspace(0, 10, 600)

    def both(fig, k, mark=False):
        k = int(max(1, k))
        ax = fig.add_axes(LEFT)
        ax.scatter(x, y, s=24, color=ds.SUB, alpha=0.6, lw=0)
        ax.plot(grid, truth(grid), color=ds.AQUA, lw=2.5, ls="--", label="本当の関係")
        ax.plot(grid, model.predict(grid[:, None], num_iteration=k), color=ds.BLUE, lw=3, label="モデルの予測")
        ax.set(xlim=(0, 10), ylim=(-4.8, 6.6), xlabel="x")
        ax.set_title("学習データと予測", loc="left", fontsize=16, color=ds.SUB)
        ax.legend(frameon=False, loc="lower right", fontsize=13)
        ax = fig.add_axes(RIGHT)
        steps = np.arange(1, k + 1)
        for values, color, name, dy in ((tr, ds.BLUE, "学習データ", -24), (va, ds.ORANGE, "検証データ", 12)):
            ax.plot(steps, values[:k], color=color, lw=3)
            ax.scatter([k], [values[k - 1]], color=color, s=60, zorder=4)
            ax.annotate(name, (k, values[k - 1]), xytext=(-8 if k > 90 else 6, dy), textcoords="offset points", fontsize=14,
                        ha="right" if k > 90 else "left", color=ds.INK)
        ax.set(xlim=(0, total * 1.04), ylim=(0, max(tr[0], va[0]) * 1.1), xlabel="木の本数")
        ax.set_title("誤差（RMSE）", loc="left", fontsize=16, color=ds.SUB)
        if mark:
            ax.axvline(best, color=ds.INK, lw=1.5, ls="--")
            ax.annotate(f"ここで採用（{best}本）", (best, 0.12), xytext=(8, 0), textcoords="offset points", fontsize=15)
        fig.text(0.95, 0.925, f"木 {k}本", ha="right", va="center", fontsize=20, color=ds.BLUE)

    m = Movie(path)
    m.scene("1. 木が少ないうちは、大まかすぎる", "青い予測はまだ平らで、緑の破線（本当の関係）をとらえていません。\n学習・検証のどちらの誤差も大きい状態です。", lambda f, p: both(f, 1 + 7 * p), 2.5, 2.5)
    m.scene("2. ちょうど良いところまで学ぶ", "木を足すと、両方の誤差が下がります。予測は本当の関係に近づきます。", lambda f, p: both(f, 8 + (best - 8) * p), 4, 2.5)
    m.scene("3. 足しすぎると、ノイズまで覚える", "学習データの誤差は下がり続けますが、検証データの誤差は上がり始めます。\n青い線が細かく振れ、点の偶然のばらつきを追っています。これが過学習です。", lambda f, p: both(f, best + (total - best) * p), 7, 3.5)
    m.scene("4. 検証の誤差が最小の本数を使う", "学習に使っていない検証データで見張り、改善が止まったら終了します。これが早期終了です。\n検証データは本数選びに使ったので、最後の評価には別のテストデータを使います。", lambda f, p: both(f, total, True), 0.1, 6, poster=True)
    return m.close()


if __name__ == "__main__":
    ds.import_lightgbm()
    build({"boosting": boosting, "histogram": histogram, "leafwise": leafwise, "early_stopping": early_stopping},
          Path(__file__).resolve().parents[1] / "assets")
