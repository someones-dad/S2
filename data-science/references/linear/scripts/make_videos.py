"""線形モデルの解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py        （全て）
    python make_videos.py fit    （1本だけ）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

LEFT, RIGHT = [0.07, 0.24, 0.40, 0.58], [0.56, 0.24, 0.40, 0.58]


def fit(path):
    import numpy as np

    rng = np.random.default_rng(4)
    x = np.sort(rng.uniform(20, 90, 24))
    y = 2.0 + 0.11 * x + rng.normal(0, 0.9, 24)
    slope, base = np.polyfit(x, y, 1)
    mid, height = x.mean(), y.mean()
    slopes = np.linspace(slope - 0.16, slope + 0.16, 161)

    def loss(a):  # 傾きごとに、点の中心を通る直線で比べる
        return float(((y - height - a * (x - mid)) ** 2).sum())
    curve = [loss(a) for a in slopes]

    def data(fig, a=None, gaps=0.0, shown=1.0, squares=False):
        from matplotlib.patches import Rectangle
        ax = fig.add_axes(LEFT)
        ax.set(xlim=(15, 95), ylim=(0, 15), xlabel="部屋の広さ（㎡）", ylabel="家賃（万円）")
        if a is not None:
            line = height + a * (x - mid)
            if gaps:
                ax.vlines(x, line, line + (y - line) * gaps, color=ds.AQUA, lw=2.5)
            if squares:
                scale = 80 / 15 * (0.58 * 7.2) / (0.40 * 12.8)  # 画面上で正方形に見える横幅に直す
                for u, v, w in zip(x, y, line):
                    ax.add_patch(Rectangle((u if u < 55 else u - abs(v - w) * scale, min(v, w)), abs(v - w) * scale, abs(v - w), color=ds.AQUA, alpha=0.25, lw=0))
            ax.plot([15, 95], [height + a * (15 - mid), height + a * (95 - mid)], color=ds.BLUE, lw=3.2)
        n = int(len(x) * shown)
        ax.scatter(x[:n], y[:n], s=48, color=ds.SUB, zorder=4, lw=0)

    def bowl(fig, a, trail=None):
        ax = fig.add_axes(RIGHT)
        ax.set(xlim=(slopes[0], slopes[-1]), ylim=(0, max(curve) * 1.05), xlabel="直線の傾き（係数）")
        ax.set_title("ずれの2乗の合計", loc="left", fontsize=16, color=ds.SUB)
        seen = slopes <= (a if trail is None else trail)
        ax.plot(slopes[seen], np.array(curve)[seen], color=ds.ORANGE, lw=3)
        ax.scatter([a], [loss(a)], s=110, color=ds.ORANGE, zorder=4)

    def sweep(fig, p):
        a = slopes[0] + (slopes[-1] - slopes[0]) * ease(p)
        data(fig, a, 1)
        bowl(fig, a)
        fig.text(0.95, 0.925, f"傾き {a:.3f}  合計 {loss(a):.0f}", ha="right", va="center", fontsize=20, color=ds.ORANGE)

    def settle(fig, p):
        a = slopes[-1] + (slope - slopes[-1]) * part(p, 0, 0.7)
        data(fig, a, 1)
        bowl(fig, a, slopes[-1])
        fig.text(0.95, 0.925, f"傾き {a:.3f}  合計 {loss(a):.0f}", ha="right", va="center", fontsize=20, color=ds.ORANGE)

    m = Movie(path)
    m.scene("1. 広さから家賃を予測したい", "灰色の点が、これまでの物件です。点の並びに最もよく合う直線を探します。", lambda f, p: data(f, shown=ease(p)), 1.5, 2.5)
    m.scene("2. 直線と点のずれを測る", "緑の線が予測のずれです。2乗して合計すると、直線の良し悪しを1つの数で表せます。\n2乗するため、大きなずれほど重く数えられます。",
            lambda f, p: data(f, slope + 0.09, part(p, 0, .5), squares=p > .6), 3, 3.5)
    m.scene("3. 傾きを変えながら、合計を比べる", "傾きを変えると、ずれの合計は谷の形に変わります。", sweep, 7, 1.5)
    m.scene("4. 谷の底が、最もよく合う直線", f"見つかった傾きは{slope:.3f}です。「1㎡広いと、家賃は平均で約{slope * 10000:,.0f}円高い」と読めます。\n変数が複数でも、同じ考え方でそれぞれの係数を決めます。", settle, 2.5, 5, poster=True)
    return m.close()


def penalty(path):
    import numpy as np

    rng = np.random.default_rng(1)
    n, width = 30, 15
    truth = np.zeros(width)
    truth[:3] = [2.0, -1.5, 1.0]
    base = rng.normal(0, 1, (430, width))
    base[:, 3:9] = 0.75 * base[:, [0, 0, 1, 1, 2, 2]] + 0.65 * base[:, 3:9]  # 一部は意味のある変数に似せる
    target = base @ truth + rng.normal(0, 2.0, 430)
    X, y, Xv, yv = base[:n], target[:n], base[n:], target[n:]
    grid = np.logspace(-2, 3.5, 160)
    paths = np.array([np.linalg.solve(X.T @ X + a * np.eye(width), X.T @ y) for a in grid])
    train = np.array([np.sqrt(np.mean((y - X @ w) ** 2)) for w in paths])
    valid = np.array([np.sqrt(np.mean((yv - Xv @ w) ** 2)) for w in paths])
    best = int(valid.argmin())
    top = float(np.abs(paths).max()) * 1.08

    def bars(fig, w, answer=False):
        ax = fig.add_axes(LEFT)
        ax.bar(range(width), w, color=[ds.BLUE if j < 3 else "#a9a9a9" for j in range(width)], width=0.7)
        if answer:
            ax.hlines(truth, np.arange(width) - 0.42, np.arange(width) + 0.42, color=ds.INK, lw=2.5)
        ax.axhline(0, color=ds.SUB, lw=1)
        ax.set(ylim=(-top, top), xlabel="変数（青の3つだけに本当は意味がある）")
        ax.set_xticks(range(width), range(1, width + 1), fontsize=11)
        ax.grid(axis="x", visible=False)
        ax.set_title("係数（黒線は本当の値）" if answer else "係数", loc="left", fontsize=16, color=ds.SUB)

    def errors(fig, k, mark=False):
        ax = fig.add_axes(RIGHT)
        for v, color, name in ((train, ds.BLUE, "学習データ"), (valid, ds.ORANGE, "検証データ")):
            ax.plot(grid[:k + 1], v[:k + 1], color=color, lw=3)
            ax.scatter([grid[k]], [v[k]], color=color, s=60, zorder=4)
            ax.annotate(name, (grid[0], v[0]), xytext=(8, 10), textcoords="offset points", fontsize=14, color=ds.INK)
        ax.set_xscale("log")
        ax.set(xlim=(grid[0], grid[-1] * 1.4), ylim=(0, max(valid) * 1.15), xlabel="正則化の強さ")
        ax.set_title("誤差（RMSE）", loc="left", fontsize=16, color=ds.SUB)
        if mark:
            ax.axvline(grid[best], color=ds.INK, lw=1.5, ls="--")
            ax.annotate("ここを採用", (grid[best], 0.15), xytext=(-8, 0), textcoords="offset points", ha="right", fontsize=15)

    def at(fig, k, **kw):
        bars(fig, paths[k], kw.get("mark", False))
        errors(fig, k, **kw)

    m = Movie(path)
    m.scene("1. 件数が少ないと、係数が暴れる", f"学習データは{n}件、変数は{width}個。本当に意味があるのは青い3つだけです。\n何も抑えないと、関係のない灰色の変数にまで大きな係数が付きます。",
            lambda f, p: bars(f, paths[0] * ease(p)), 1.5, 4)
    m.scene("2. 係数が大きいことに「罰」を与える", "正則化を強めると、係数は0に近づきます。学習データの誤差は増えますが、\n新しいデータ（検証）の誤差は、途中まで下がります。", lambda f, p: at(f, int((best) * p)), 6, 2.5)
    m.scene("3. 強すぎると、意味のある変数まで消える", "さらに強めると、どちらの誤差も大きくなります。", lambda f, p: at(f, int(best + (159 - best) * p)), 4, 2.5)
    m.scene("4. 検証データの誤差が最小の強さを選ぶ", "このスキルは6段階の強さを試し、検証データで最も良いものを自動で選びます。",
            lambda f, p: (bars(f, paths[best], True), errors(f, 159, True)), 0.1, 5, poster=True)
    return m.close()


def logistic(path):
    import numpy as np

    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(0, 60, 70))
    y = (rng.random(70) < 1 / (1 + np.exp(0.17 * (x - 25)))).astype(int)
    # ニュートン法で係数を求める
    Z, w = np.column_stack([np.ones(70), x]), np.zeros(2)
    for _ in range(30):
        q = 1 / (1 + np.exp(-Z @ w))
        w += np.linalg.solve(Z.T @ (Z * (q * (1 - q))[:, None]), Z.T @ (y - q))
    grid = np.linspace(-5, 65, 400)
    prob = 1 / (1 + np.exp(-(w[0] + w[1] * grid)))
    line = np.polyval(np.polyfit(x, y, 1), grid)
    border = -w[0] / w[1]
    BOX = [0.09, 0.24, 0.86, 0.58]

    def frame(fig):
        ax = fig.add_axes(BOX)
        ax.scatter(x[y == 0], y[y == 0], s=60, color=ds.SUB, alpha=0.6, lw=0)
        ax.scatter(x[y == 1], y[y == 1], s=60, color=ds.ORANGE, alpha=0.7, lw=0)
        ax.set(xlim=(-3, 63), ylim=(-0.35, 1.35), xlabel="契約月数")
        ax.set_yticks([0, 0.5, 1], ["0（継続）", "0.5", "1（解約）"])
        return ax

    def straight(fig, p):
        ax = frame(fig)
        n = max(2, int(400 * ease(p)))
        ax.plot(grid[:n], line[:n], color="#999999", lw=3)
        for lo, hi in ((-0.35, 0), (1, 1.35)):
            ax.axhspan(lo, hi, color="#fde3d5", alpha=0.6, lw=0)

    def bend(fig, p, limit=None):
        ax = frame(fig)
        t = ease(p)
        ax.plot(grid, line * (1 - t) + prob * t, color=ds.BLUE, lw=3.6)
        return ax

    def read(fig, p):
        ax = bend(fig, 1)
        at = 5 + 45 * ease(p)
        v = 1 / (1 + np.exp(-(w[0] + w[1] * at)))
        ax.plot([at, at, -3], [-0.35, v, v], color=ds.INK, lw=1.5, ls="--")
        ax.scatter([at], [v], s=130, color=ds.BLUE, zorder=5)
        fig.text(0.95, 0.925, f"契約{at:.0f}か月 → 解約の確率 {f'{v:.0%}' if v >= .01 else '1%未満'}", ha="right", va="center", fontsize=20, color=ds.BLUE)

    def border_view(fig, p):
        ax = bend(fig, 1)
        ax.axvspan(-3, border, color=ds.ORANGE, alpha=0.10 * ease(p), lw=0)
        ax.axvline(border, color=ds.INK, lw=2, ls="--")
        ax.text(border - 1, 1.2, "「解約」と予測", ha="right", fontsize=16)
        ax.text(border + 1, 1.2, "「継続」と予測", ha="left", fontsize=16)

    odds = np.exp(w[1])
    m = Movie(path)
    m.scene("1. 0か1を当てるのに、直線は合わない", "答えが「解約した＝1」「していない＝0」の場合、直線では0より小さい値や\n1より大きい値（薄いオレンジの範囲）が出てしまい、確率として読めません。", straight, 2, 4)
    m.scene("2. S字の曲線に通し、確率に変える", "直線の値をS字の関数に通すと、必ず0から1の間に収まります。\nこれがロジスティック回帰です。", bend, 2.5, 3.5)
    m.scene("3. 曲線の高さが、予測される確率", "契約月数が短いほど解約の確率が高く、長くなると0に近づきます。", read, 6, 2, poster=True)
    m.scene("4. 確率0.5を境に、2つに分ける", f"この例の境目は約{border:.0f}か月です。見逃しを減らしたいなら、境目の確率を0.5より下げます。\n係数は、契約が1か月延びると解約のオッズが約{odds:.2f}倍になる、と読めます。", border_view, 1.5, 5.5)
    return m.close()


if __name__ == "__main__":
    build({"fit": fit, "penalty": penalty, "logistic": logistic}, Path(__file__).resolve().parents[1] / "assets")
