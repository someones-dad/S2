"""主成分分析の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py         （全て）
    python make_videos.py axis    （1本だけ）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

LEFT, RIGHT = [0.07, 0.24, 0.40, 0.58], [0.56, 0.24, 0.40, 0.58]


def axis(path):
    import numpy as np

    rng = np.random.default_rng(5)
    f = rng.normal(0, 1, 60)
    X = np.column_stack([f + rng.normal(0, .38, 60), f + rng.normal(0, .38, 60)])
    X = (X - X.mean(0)) / X.std(0)
    angles = np.linspace(0, np.pi, 181)
    kept = np.array([(X @ [np.cos(a), np.sin(a)]).var() for a in angles]) / X.var(0).sum()
    best = float(angles[kept.argmax()])
    BIG = [0.27, 0.19, 0.46, 0.67]

    def plane(fig, box):
        ax = fig.add_axes(box)
        ax.set(xlim=(-3, 3), ylim=(-3, 3), xlabel="数学（標準化）", ylabel="理科（標準化）", xticks=[], yticks=[])
        ax.set_aspect("equal")
        return ax

    def cast(ax, angle, amount=1.0, lines=True, points=0.6):
        u = np.array([np.cos(angle), np.sin(angle)])
        ax.plot([-4 * u[0], 4 * u[0]], [-4 * u[1], 4 * u[1]], color=ds.ORANGE, lw=2.5, zorder=1)
        shadow = (X @ u)[:, None] * u
        now = X + (shadow - X) * amount
        if lines:
            for a, b in zip(X, now):
                ax.plot([a[0], b[0]], [a[1], b[1]], color="#bdbdbd", lw=1, zorder=1)
        ax.scatter(*X.T, s=36, color=ds.SUB, alpha=points, lw=0, zorder=2)
        ax.scatter(*now.T, s=36, color=ds.ORANGE, lw=0, zorder=3)

    def sweep(fig, p):
        a = np.pi * p * 0.9999
        k = int(a / np.pi * 180)
        cast(plane(fig, [0.05, 0.22, 0.40, 0.62]), angles[k])
        amount(fig, k)

    def amount(fig, k, mark=False):
        ax = fig.add_axes(RIGHT)
        ax.plot(np.degrees(angles[:k + 1]), kept[:k + 1], color=ds.BLUE, lw=3)
        ax.scatter([np.degrees(angles[k])], [kept[k]], s=80, color=ds.BLUE, zorder=4)
        ax.set(xlim=(0, 180), ylim=(0, 1.05), xlabel="軸の角度（度）", xticks=range(0, 181, 45))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_title("影の広がり（残る情報の割合）", loc="left", fontsize=16, color=ds.SUB)
        if mark:
            ax.scatter([np.degrees(best)], [kept.max()], s=420, facecolor="none", edgecolor=ds.INK, lw=2.5, zorder=5)
        fig.text(0.95, 0.925, f"残る情報 {kept[k]:.0%}", ha="right", va="center", fontsize=20, color=ds.BLUE)

    def settled(fig, p):
        cast(plane(fig, [0.05, 0.22, 0.40, 0.62]), best)
        ax = fig.add_axes(RIGHT)
        ax.plot(np.degrees(angles), kept, color=ds.BLUE, lw=3)
        ax.scatter([np.degrees(best)], [kept.max()], s=420, facecolor="none", edgecolor=ds.INK, lw=2.5, zorder=5)
        ax.set(xlim=(0, 180), ylim=(0, 1.05), xlabel="軸の角度（度）", xticks=range(0, 181, 45))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_title("影の広がり（残る情報の割合）", loc="left", fontsize=16, color=ds.SUB)

    def flatten(fig, p):
        t, u = ease(p), np.array([np.cos(best), np.sin(best)])
        v = np.array([-u[1], u[0]])
        a, b = X @ u, X @ v
        ax = fig.add_axes([0.07, 0.30, 0.88, 0.46])
        turn = best * (1 - t)
        e1, e2 = np.array([np.cos(turn), np.sin(turn)]), np.array([-np.sin(turn), np.cos(turn)])
        pos = a[:, None] * e1 + (b * (1 - t))[:, None] * e2
        ax.plot([-3.4 * e1[0], 3.4 * e1[0]], [-3.4 * e1[1], 3.4 * e1[1]], color=ds.ORANGE, lw=2.5)
        ax.scatter(*pos.T, s=48, color=ds.BLUE, alpha=.7, lw=0, zorder=3)
        ax.set(xlim=(-5.6, 5.6), ylim=(-2.6, 2.6))
        ax.set_aspect("equal")
        ax.axis("off")
        if t == 1:
            ax.text(-3.5, -0.8, "理系科目が苦手", ha="center", fontsize=16, color=ds.SUB)
            ax.text(3.5, -0.8, "理系科目が得意", ha="center", fontsize=16, color=ds.SUB)

    m = Movie(path)
    m.scene("1. 似た動きをする2つの変数", "点が1人の生徒です。数学が高い人は理科も高く、2つの数字は同じような情報を持っています。\n1つの数字にまとめられないでしょうか。",
            lambda f, p: plane(f, BIG).scatter(*X.T, s=36, color=ds.SUB, alpha=.7, lw=0), 0.1, 4.5)
    m.scene("2. 1本の軸に、影を落とす", "各点から軸へ垂直に下ろした位置（オレンジ）が、まとめた後の値です。", lambda f, p: cast(plane(f, BIG), 0.15, ease(p)), 2.5, 2.5)
    m.scene("3. 軸を回し、影が最も広がる向きを探す", "影が広がるほど、点どうしの違いがよく残ります。重なってしまう向きでは、違いが失われます。", sweep, 8, 1)
    m.scene("4. 最も広がる向きが、第1主成分", f"この向きなら、2つの変数の情報の{kept.max():.0%}が1つの数字に残ります。\n残りの{1 - kept.max():.0%}は、これと直角な第2主成分が受け持ちます。", settled, 0.1, 5, poster=True)
    m.scene("5. 2つの数字が、1つの「理系の得意さ」になった", "軸の意味は計算からは出てきません。どの変数が強く関わるかを見て、人が名前を付けます。", flatten, 3, 4.5)
    return m.close()


def many(path):
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap

    rng = np.random.default_rng(11)
    names = ["数学", "理科", "情報", "国語", "英語", "社会", "体育", "音楽"]
    n = 200
    science, words = rng.normal(0, 1, (2, n))
    X = np.column_stack([science, science, science, words, words, words, 0 * words, 0 * words])
    X = X + rng.normal(0, 1, (n, 8)) * np.array([.5, .55, .7, .5, .55, .7, 1, 1])
    X = (X - X.mean(0)) / X.std(0)

    def solve(M):
        _, s, v = np.linalg.svd(M - M.mean(0), full_matrices=False)
        return s ** 2 / (s ** 2).sum(), v * np.sign(v[np.arange(len(v)), np.abs(v).argmax(1)])[:, None], s
    ratio, axes, size = solve(X)
    null = np.percentile([solve(np.column_stack([rng.permutation(c) for c in X.T]))[0] for _ in range(50)], 95, axis=0)
    loading = axes * size[:, None] / np.sqrt(n)
    scores = X @ axes[:2].T
    corr = np.corrcoef(X, rowvar=False)
    cmap = LinearSegmentedColormap.from_list("d", [ds.BLUE, "#efefef", ds.ORANGE])

    def matrix(fig, p):
        ax = fig.add_axes([0.32, 0.19, 0.36, 0.64])
        shown = np.where(np.add.outer(range(8), range(8)) <= 15 * ease(p), corr, 0)
        ax.imshow(shown, cmap=cmap, vmin=-1, vmax=1)
        ax.set_xticks(range(8), names, fontsize=13)
        ax.set_yticks(range(8), names, fontsize=13)
        ax.grid(False)

    def scree(fig, p):
        ax = fig.add_axes([0.09, 0.24, 0.86, 0.58])
        t = part(p, 0, .5)
        ax.bar(range(1, 9), ratio * t, color=[ds.BLUE if r > q and p > .9 else "#bfbfbf" for r, q in zip(ratio, null)], width=.65)
        if p > .5:
            k = max(2, int(8 * part(p, .5, .9)))
            ax.plot(range(1, k + 1), null[:k], color=ds.ORANGE, lw=3, marker="o")
            if p > .9:
                ax.annotate("偶然の水準", (8, null[7]), xytext=(0, 12), textcoords="offset points", ha="right")
        for i in range(8):
            inside = "white" if ratio[i] > null[i] and p > .9 else ds.INK
            ax.text(i + 1, .006, f"{ratio[i]:.0%}" if t == 1 else "", ha="center", fontsize=14, color=inside)
        ax.set(ylim=(0, .42), xticks=range(1, 9), xlabel="主成分の番号", ylabel="説明できる情報の割合", yticks=[])
        ax.grid(False)

    def meaning(fig, p):
        for c in range(2):
            ax = fig.add_axes([0.10 + .47 * c, 0.22, 0.36, 0.58])
            v = loading[c] * ease(p)
            ax.barh(range(8), v, color=[ds.BLUE if abs(z) > .5 else "#bfbfbf" for z in loading[c]], height=.65)
            ax.set_yticks(range(8), names)
            ax.invert_yaxis()
            ax.axvline(0, color=ds.SUB, lw=1)
            ax.set(xlim=(-1.05, 1.05), xlabel="軸との相関")
            ax.grid(axis="y", visible=False)
            ax.set_title(f"第{c + 1}主成分", loc="left", fontsize=17)

    def flat(fig, p):
        ax = fig.add_axes([0.27, 0.21, 0.46, 0.63])
        ax.scatter(*scores.T, s=34, color=ds.BLUE, alpha=.6 * ease(p), lw=0)
        ax.axhline(0, color=ds.SUB, lw=1)
        ax.axvline(0, color=ds.SUB, lw=1)
        ax.set(xlabel="第1主成分（総合的な学力）", ylabel="第2主成分（上ほど理系寄り）", xticks=[], yticks=[])

    # 下の説明文が計算結果と合っていることを確かめる
    assert (loading[0, :6] > .5).all() and (loading[1, :3] > .5).all() and (loading[1, 3:6] < -.5).all()
    m = Movie(path)
    m.scene("1. 8科目の成績には、似た動きの組がある", "色は科目どうしの相関です。数学・理科・情報と、国語・英語・社会の2組が見えます。", matrix, 2, 4)
    m.scene("2. 軸ごとに、持っている情報の量を測る", f"オレンジは、科目どうしの関連を壊したデータで得られる「偶然の水準」です。\nこれを超える2本だけに意味があり、合わせて情報の{ratio[:2].sum():.0%}を持ちます。", scree, 4, 4.5, poster=True)
    m.scene("3. 関わりの強い変数から、軸の意味を読む", "第1主成分は6科目全てと同じ向きに関わるので「総合的な学力」、第2主成分は理系と文系で\n向きが逆なので「理系寄りか文系寄りか」と読めます。体育と音楽は、ほとんど関わりません。", meaning, 1.5, 5.5)
    m.scene("4. 8つの数字が、1枚の図になった", f"200人の成績を平面に並べられます。ただし{1 - ratio[:2].sum():.0%}の情報は捨てているため、\n図で近く見えても、体育や音楽の成績は大きく違うかもしれません。", flat, 1, 5.5)
    return m.close()


if __name__ == "__main__":
    build({"axis": axis, "many": many}, Path(__file__).resolve().parents[1] / "assets")
