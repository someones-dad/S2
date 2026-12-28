"""データ変換の解説動画を作る。

例: python make_videos.py          （全て）
    python make_videos.py window   （1本だけ）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402


def canvas(fig):
    """画面全体を 128×72 の座標として使う下地。"""
    ax = fig.add_axes([0, 0, 1, 1], zorder=-1)
    ax.set(xlim=(0, 128), ylim=(0, 72))
    ax.axis("off")
    return ax


def cell(ax, x, y, w, h, text="", face="white", color=ds.INK, size=15, alpha=1.0, edge="#bbbbbb"):
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, lw=1.2, alpha=alpha))
    if text != "":
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, alpha=alpha)


def arrow(ax, x0, y0, x1, y1, alpha=1.0):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops={"arrowstyle": "-|>", "color": ds.ORANGE, "lw": 3, "alpha": alpha,
                                                       "mutation_scale": 22})


def table(path):
    head = ["契約月数", "プラン", "登録日", "月額"]
    rows = [["12", "標準", "2025-04-01", "1980"], ["3", "ライト", "2025-12-15", ""],
            ["40", "標準", "2022-08-09", "2050"], ["7", "上位", "2025-09-20", "3980"]]
    code = {"ライト": "0", "上位": "1", "標準": "2"}
    lgbm_head = ["契約月数", "プラン", "登録_年", "登録_月", "登録_日", "月額"]
    lgbm = [[r[0], code[r[1]], str(int(r[2][:4])), str(int(r[2][5:7])), str(int(r[2][8:])), r[3] or "NaN"] for r in rows]
    source = {0: 0, 1: 1, 2: 2, 3: 2, 4: 2, 5: 3}

    def original(ax, highlight=None, alpha=1.0):
        for j, name in enumerate(head):
            on = highlight == j
            cell(ax, 5 + 11.5 * j, 52, 11.5, 6, name, "#f3f3f3" if not on else ds.ORANGE, "white" if on else ds.INK, 14, alpha)
            for i, r in enumerate(rows):
                empty = r[j] == ""
                cell(ax, 5 + 11.5 * j, 45 - 7 * i, 11.5, 7, "空欄" if empty else r[j],
                     "#fde3d5" if on else "white", ds.SUB if empty else ds.INK, 13 if j == 2 else 15, alpha)

    def result(ax, columns, blend, names, data, x0=62.0, width=10.2):
        for j in columns:
            a = blend if j == columns[-1] or source.get(j) == source.get(columns[-1]) else 1.0
            cell(ax, x0 + width * j, 52, width, 6, names[j], ds.PALE, size=13, alpha=a)
            for i, r in enumerate(data):
                cell(ax, x0 + width * j, 45 - 7 * i, width, 7, r[j], alpha=a)

    def column_scene(k):
        done = [j for j in source if source[j] <= k]

        def draw(fig, p):
            ax = canvas(fig)
            original(ax, k)
            result(ax, done, part(p, .35, .9), lgbm_head, lgbm)
            arrow(ax, 52.5, 38, 60.5, 38, part(p, 0, .3))
        return draw

    m = Movie(path)
    m.scene("1. 元の表は、そのままでは計算できない", "文字、日付、空欄が混ざっています。手法に渡すには、全てを数値の行列にする必要があります。",
            lambda f, p: original(canvas(f), alpha=ease(p)), 1, 3.5)
    m.scene("2. 数値の列は、そのまま移す", "契約月数はもともと数値なので、値を変えずに使います。", column_scene(0), 2, 1.5)
    m.scene("3. カテゴリは番号に置き換える", "ライト＝0、上位＝1、標準＝2 のように番号を付けます。番号の大小に意味はないので、\nLightGBMには「この列はカテゴリ」と伝え、大小としては扱わせません。", column_scene(1), 2, 5)
    m.scene("4. 日付は、年・月・日などに分ける", "1つの列が複数の数値の列に増えます。季節や曜日の影響を学べるようになります。", column_scene(2), 2, 3.5)
    m.scene("5. 空欄は「欠損」のまま渡す", "LightGBMは欠損（NaN）を扱えるため、推測した値で埋めません。\n欠損していること自体も、予測の手がかりにできます。", column_scene(3), 2, 4, poster=True)

    other_head = ["契約月数", "ライト", "上位", "標準", "月額"]
    months, fees = [12, 3, 40, 7], [1980, 2050, 2050, 3980]  # 空欄は中央値2050で補完
    scale = lambda v: [(t - sum(v) / 4) / (sum((u - sum(v) / 4) ** 2 for u in v) / 4) ** .5 for t in v]  # noqa: E731
    sm, sf = scale(months), scale(fees)
    other = [[f"{sm[i]:.1f}", *("1" if r[1] == c else "0" for c in ("ライト", "上位", "標準")), f"{sf[i]:.1f}"]
             for i, r in enumerate(rows)]

    def alternative(fig, p):
        ax = canvas(fig)
        original(ax)
        arrow(ax, 52.5, 38, 60.5, 38)
        a = ease(p)
        for j, name in enumerate(other_head):
            cell(ax, 62 + 12 * j, 52, 12, 6, name, "#c9efe7", size=13, alpha=a)
            for i, r in enumerate(other):
                cell(ax, 62 + 12 * j, 45 - 7 * i, 12, 7, r[j], alpha=a)
        ax.text(62, 18.5, "（日付の列は省略）", fontsize=13, color=ds.SUB, alpha=a)

    m.scene("6. 別の手法なら、違う形に変える", "例えば距離を使う手法では、カテゴリを0/1の列に広げ、空欄を補い、数値の大きさをそろえます。\n手法ごとの仕様（method.json）を読んで、変換方法を自動で切り替えます。", alternative, 1.5, 6)
    return m.close()


def window(path):
    import numpy as np

    rng = np.random.default_rng(4)
    n, w = 14, 5
    series = np.round(50 + 12 * np.sin(np.arange(n) / 1.6) + rng.normal(0, 3, n)).astype(int)
    size, x0, y0 = 7.6, 10.5, 49

    def strip(ax, k=None, blend=1.0):
        for i, v in enumerate(series):
            inside = k is not None and k <= i < k + w
            goal = k is not None and i == k + w
            cell(ax, x0 + size * i, y0, size, 7, v, ds.BLUE if inside else ds.ORANGE if goal else "white",
                 "white" if inside or goal else ds.INK)
            ax.text(x0 + size * (i + .5), y0 + 9, f"{i + 1}日", ha="center", fontsize=12, color=ds.SUB)

    def rows(ax, count, blend=1.0):
        h = 3.35
        ax.text(29.5 + 4 * w, 44.2, "入力 X", ha="center", va="center", fontsize=16, color=ds.BLUE)
        ax.text(33.5 + 8 * w + 4, 44.2, "答え y", ha="center", va="center", fontsize=16, color=ds.ORANGE)
        for r in range(count):
            a = blend if r == count - 1 else 1.0
            y = 38.6 - h * r
            ax.text(27, y + h / 2, f"{r + 1}件目", ha="right", va="center", fontsize=12, color=ds.SUB, alpha=a)
            for j in range(w):
                cell(ax, 29.5 + 8 * j, y, 8, h, series[r + j], ds.PALE, size=13, alpha=a)
            cell(ax, 33.5 + 8 * w, y, 8, h, series[r + w], "#fde3d5", size=13, alpha=a)

    def slide(fig, p):
        ax = canvas(fig)
        position = p * (n - w)
        k = min(n - w - 1, int(position))
        strip(ax, k)
        rows(ax, k + 1, part(position - k, 0, .5))

    def cube(fig, p):
        ax = canvas(fig)
        colors = [("気温", ds.AQUA), ("売上", ds.BLUE)]
        for layer, (name, color) in enumerate(colors):
            dx = 5 * (1 - layer)
            for r in range(5):
                for j in range(w):
                    cell(ax, 12 + dx + 6 * j, 42 - 5.5 * r + dx * .8, 6, 5.5, "", color, alpha=.35 if layer == 0 else .9, edge="white")
        ax.text(27, 15.4, "(件数, 時点数, 特徴量数)", ha="center", fontsize=17)
        ax.text(27, 57, "3次元のまま", ha="center", fontsize=18)
        for k, (name, color) in enumerate(colors):
            cell(ax, 49.5, 42 - 6 * k, 2.4, 2.4, "", color, edge="white")
            ax.text(53, 43.2 - 6 * k, name, va="center", fontsize=14)
        a = part(p, .15, .45)
        arrow(ax, 58, 34, 67, 34, a)
        shown = int(10 * part(p, .4, 1))
        for c in range(shown):
            color = ds.AQUA if c % 2 else ds.BLUE
            for r in range(5):
                cell(ax, 70 + 5 * c, 42 - 5.5 * r, 5, 5.5, "", color, alpha=.9 if c % 2 == 0 else .45, edge="white")
        ax.text(95, 57, "横に並べて2次元に", ha="center", fontsize=18, alpha=a)
        ax.text(95, 15.4, "(件数, 時点数 × 特徴量数)", ha="center", fontsize=17, alpha=a)

    m = Movie(path)
    m.scene("1. 時系列は、1本の長い列", "日ごとの売上が並んでいるだけでは「入力」と「答え」の区別がありません。",
            lambda f, p: strip(canvas(f)), 0.1, 3.5)
    m.scene("2. 窓をずらしながら切り出す", f"青い{w}日分を入力、次のオレンジの1日を答えとします。\n窓を1日ずつ右へ動かすと、学習に使える行が1件ずつ増えます。", slide, 12, 1.5)
    m.scene("3. 1次元の系列が、2次元の表になった", f"{n}日分の系列から、入力（{n - w}, {w}）の表と{n - w}個の答えができました。\n答えは必ず入力より後の日なので、未来の情報は混ざりません。",
            lambda f, p: (lambda ax: (strip(ax, n - w - 1), rows(ax, n - w)))(canvas(f)), 0.1, 5, poster=True)
    m.scene("4. 特徴量が複数あれば3次元になる", "売上と気温のように列が2つあると、データは「件数 × 時点数 × 特徴量数」の箱になります。\n2次元しか受け取らないLightGBMには、時点を横に並べて渡します。", cube, 4, 5.5)
    return m.close()


def shape(path):
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap

    vectors = [[4, 7, 2], [5, 1, 8, 3, 6, 2, 9], [6, 3, 5, 4, 1]]
    size = 5
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", ds.BLUE])
    digit = np.array([[0, 1, 1, 1, 0], [1, 0, 0, 0, 1], [0, 0, 0, 1, 0], [0, 1, 1, 0, 0], [1, 1, 1, 1, 1]]) * .8 + .08

    def align(fig, p):
        ax = canvas(fig)
        cut, fill = part(p, .15, .5), part(p, .55, .95)
        for r, v in enumerate(vectors):
            y = 47 - 12 * r
            ax.text(18, y + 4, f"{r + 1}件目", ha="right", va="center", fontsize=17, color=ds.SUB)
            for j in range(max(size, len(v))):
                if j < len(v):
                    over = j >= size
                    cell(ax, 22 + 12 * j, y, 12, 8, v[j], "#fde3d5" if over and cut else ds.PALE, size=18,
                         alpha=1 - .8 * cut if over else 1)
                else:
                    cell(ax, 22 + 12 * j, y, 12, 8, "NaN", "#eeeeee", ds.SUB, 16, alpha=fill)
        ax.plot([22 + 12 * size] * 2, [20, 58], color=ds.ORANGE, lw=3, alpha=max(.15, cut))
        ax.text(22 + 12 * size, 59.6, f"そろえる長さ {size}", ha="center", fontsize=16, color=ds.INK, alpha=max(.01, cut))

    def image(ax, x, y, s, alpha=1.0):
        for i in range(5):
            for j in range(5):
                cell(ax, x + s * j, y - s * i, s, s, "", cmap(digit[i, j]), alpha=alpha)

    def flatten(fig, p):
        ax = canvas(fig)
        image(ax, 50, 50, 5.6)
        ax.text(80, 41, "画像 1枚\n(5, 5)", fontsize=18, va="center", linespacing=1.6)
        small = 4.5
        for i in range(5):
            t = part(p, i * .17, i * .17 + .3)
            for j in range(5):
                x = (50 + 5.6 * j) * (1 - t) + (7.7 + small * (5 * i + j)) * t
                y = (50 - 5.6 * i) * (1 - t) + 17.5 * t
                s = 5.6 * (1 - t) + small * t
                if t > 0:
                    cell(ax, x, y, s, s, "", cmap(digit[i, j]))
        ax.text(121.5, 24.5, "長さ25のベクトル", ha="right", fontsize=16, color=ds.SUB, alpha=part(p, .8, 1))

    def stack(fig, p):
        ax = canvas(fig)
        rng = np.random.default_rng(0)
        shown = int(np.ceil(9 * p))
        for r in range(shown):
            row = digit.ravel() if r == 0 else rng.random(25) * .85
            for j in range(25):
                cell(ax, 14 + 4 * j, 52 - 4 * r, 4, 4, "", cmap(row[j]))
        ax.text(64, 58.3, "特徴量数 25（1枚を平らにした長さ）", ha="center", fontsize=16, color=ds.SUB)
        ax.text(11.5, 38, "件\n数", ha="center", va="center", fontsize=16, color=ds.SUB)

    m = Movie(path)
    m.scene("1. 長さの違うベクトルをそろえる", "手法に渡す表は、全ての行が同じ長さでなければなりません。\n長い分は切り捨て、足りない分は欠損（NaN）で埋めます。", align, 6, 4, poster=True)
    m.scene("2. 画像は、1行ずつ並べて平らにする", "縦5×横5の画像を上の行から順につなぎ、長さ25の1本のベクトルにします。", flatten, 6, 3)
    m.scene("3. 1件を1行として積み重ねる", "画像がN枚なら、形は（N, 5, 5）から（N, 25）に変わります。\nただし「隣り合う画素」という位置関係は失われるため、画像に強い手法には平らにせず渡します。", stack, 2.5, 6)
    return m.close()


if __name__ == "__main__":
    build({"table": table, "window": window, "shape": shape}, Path(__file__).resolve().parents[1] / "assets")
