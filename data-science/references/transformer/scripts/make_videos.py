"""Transformerの解説動画を作る。「R5.3.4 → 2023-03-04」の値は、実際に学習したモデルのもの。

例: python make_videos.py            （全て）
    python make_videos.py attention   （1本だけ）
"""
from __future__ import annotations

import os
from pathlib import Path

import demo
import ds_common as ds
import model as tf
from video_kit import Movie, build, part

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

GRAY, WARM = "#ececec", "#fbd3bb"
SIGNED = LinearSegmentedColormap.from_list("s", ["#c2500f", ds.ORANGE, "#ffffff", ds.BLUE, "#0d4c9b"])
SHARE = LinearSegmentedColormap.from_list("b", ["#ffffff", ds.PALE, ds.BLUE, "#0d3f80"])
IN = [*demo.SOURCE, "終"]
OUT = [*demo.TARGET, "終"]


def canvas(fig):
    """横16×縦7.2の、目盛りのない描画面。"""
    ax = fig.add_axes([.03, .13, .94, .75])
    ax.set(xlim=(0, 16), ylim=(0, 7.2))
    ax.axis("off")
    return ax


def low(text):
    """「.」や「,」が中黒に見えないように、下へずらす量。"""
    return .2 if text in (".", ",") else 0


def box(ax, x, y, w, h, text="", color=GRAY, size=16, alpha=1.0, ink=ds.INK, edge="none"):
    """中心 (x, y) に角の丸い箱を描く。"""
    if alpha > 0:
        ax.add_patch(FancyBboxPatch((x - w / 2 + .08, y - h / 2 + .08), w - .16, h - .16, boxstyle="round,pad=.08", fc=color, ec=edge, lw=2, alpha=alpha, zorder=3))
        ax.text(x, y - low(text), text, ha="center", va="center", fontsize=size, color=ink, alpha=alpha, zorder=5, linespacing=1.4)


def arrow(ax, a, b, color="#9a9a9a", lw=2.5, alpha=1.0, rad=0.0):
    if alpha > 0:
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>,head_width=.3,head_length=.6", color=color, lw=lw, alpha=alpha, shrinkA=0, shrinkB=0,
                                              connectionstyle=f"arc3,rad={rad}"), zorder=2)


def strip(ax, x, y, values, w=.3, h=.42, limit=2.0, alpha=1.0, upright=False):
    """ベクトルを、色の付いたマスの列で描く。青が正、オレンジが負。(x, y) は中心。"""
    n = len(values)
    for i, v in enumerate(values):
        at = (x + (i - n / 2) * w, y - h / 2) if not upright else (x - h / 2, y + (n / 2 - 1 - i) * w)
        ax.add_patch(Rectangle(at, *((w, h) if not upright else (h, w)), fc=SIGNED(.5 + np.clip(v / limit, -1, 1) / 2), ec="#b8b8b8", lw=.8, alpha=alpha, zorder=4))


def note(ax, x, y, text, size=15, color=ds.SUB, ha="center", alpha=1.0, weight="normal"):
    ax.text(x, y - low(text) * .8, text, ha=ha, va="center", fontsize=size, color=color, alpha=alpha, linespacing=1.5, zorder=6, weight=weight)


def grid(ax, matrix, x, y, cell, xs=None, ys=None, digits=None, cmap=SHARE, top=1.0, size=13, alpha=1.0, h=None):
    """左上を (x, y) として、数の表を色付きで描く。"""
    h = h or cell
    for i, row in enumerate(matrix):
        for j, v in enumerate(row):
            value = .5 + np.clip(v / top, -1, 1) / 2 if cmap is SIGNED else np.clip(v / top, 0, 1)
            ax.add_patch(Rectangle((x + j * cell, y - (i + 1) * h), cell, h, fc=cmap(value), ec="#d0d0d0", lw=.8, alpha=alpha, zorder=3))
            if digits is not None:
                dark = value > .62 if cmap is SHARE else abs(value - .5) > .33
                ax.text(x + (j + .5) * cell, y - (i + .5) * h, f"{v:.{digits}f}", ha="center", va="center", fontsize=size, color="white" if dark else ds.INK, alpha=alpha, zorder=5)
    for j, t in enumerate(xs or []):
        note(ax, x + (j + .5) * cell, y + .27, t, size + 1, ds.INK, alpha=alpha)
    for i, t in enumerate(ys or []):
        note(ax, x - .3, y - (i + .5) * h, t, size + 1, ds.INK, alpha=alpha)


def tokens(ax, y, names, x0=1.0, step=1.0, color=GRAY, shown=99, w=.8, size=18, hot=()):
    for i, t in enumerate(names[:shown]):
        box(ax, x0 + i * step, y, w, .8, t, WARM if i in hot else color, size)


def overview(path):
    model, tok, _ = demo.load()
    seen, prob, memory = demo.look(model, tok)
    movie = Movie(path)

    def cut(fig, p):
        ax = canvas(fig)
        box(ax, 8, 5.6, 4.2, 1.1, demo.SOURCE, GRAY, 30)
        q = part(p, .2, .9)
        for i, t in enumerate(IN):
            goal = 3.2 + 1.6 * i
            box(ax, 8 + (goal - 8) * q, 5.6 - 2.6 * q, 1.1, 1.1, t, ds.PALE, 24, alpha=min(1, q * 2))
        note(ax, 12.8, 2.0, "文の終わりを示す印", 16, alpha=part(p, .85, 1))
    movie.scene("1. 入力を、小さな単位（トークン）に切り分ける", "日付「R5.3.4」（令和5年3月4日の略記）を「2023-03-04」に書き直す例で、全体を追います。\nここでは1文字が1トークンです。", cut)

    def encode(fig, p):
        ax = canvas(fig)
        for i, t in enumerate(IN):
            x = 1.2 + 1.05 * i
            box(ax, x, .8, .85, .8, t, GRAY, 20)
            arrow(ax, (x, 1.3), (x, 2.0), alpha=part(p, 0, .3))
            arrow(ax, (x, 3.75), (x, 4.35), alpha=part(p, .5, .7))
            q = part(p, .55, 1)
            if q:
                strip(ax, x, 5.4, memory[i, :8], .22, .5, 1.6, q, upright=True)
        box(ax, 4.35, 2.9, 7.4, 1.4, "エンコーダー（読む係）", WARM, 22, part(p, .1, .4))
        note(ax, 4.35, 6.8, "文字ごとに1本ずつの、数の列", 16, alpha=part(p, .8, 1))
        note(ax, 9.4, 5.4, "青が正、オレンジが負の数。\n64個のうち、先頭の8個だけを描いています。\nその文字だけでなく、\nまわりの文字の情報も混ざった\n「意味のメモ」です。", 17, ds.INK, "left", part(p, .75, 1))
    movie.scene("2. エンコーダーが、入力の全体を読む", "全ての文字を同時に読み、文字ごとに、意味を表す数の列（ベクトル）を作ります。", encode, 3.5, 3.5)

    def write(k_from, k_to):
        def draw(fig, p):
            ax = canvas(fig)
            k = min(k_to, k_from + int(p * (k_to - k_from + 1) * .999))
            box(ax, 1.9, 5.9, 3.2, .9, "入力の意味のメモ", ds.PALE, 16)
            arrow(ax, (3.6, 5.9), (4.6, 5.0))
            box(ax, 6.3, 4.6, 3.2, 1.5, "デコーダー\n（書く係）", WARM, 20)
            note(ax, 1.2, 1.5, "ここまでの出力", 15, ha="center")
            for i, t in enumerate(["始", *OUT[:k]]):
                box(ax, 2.9 + .95 * i, 1.5, .82, .8, t, GRAY, 20)
            arrow(ax, (6.3, 2.1), (6.3, 3.7))
            note(ax, 6.6, 2.9, "いままで書いた文字も読む", 14, ha="left")
            arrow(ax, (8.0, 4.6), (9.2, 4.6))
            note(ax, 9.5, 6.75, "次に来る文字の確率", 16, ds.INK, "left")
            for r, j in enumerate(np.argsort(-prob[k])[:3]):
                y, v = 5.9 - 1.15 * r, prob[k, j]
                name = "終" if j == tf.EOS else tok.tokens[j]
                box(ax, 9.9, y, .8, .8, name, WARM if r == 0 else GRAY, 20)
                ax.add_patch(Rectangle((10.5, y - .28), 4 * v, .56, color=ds.ORANGE if r == 0 else "#b8b8b8", zorder=3))
                note(ax, 10.65 + 4 * v, y, f"{v:.0%}" if v >= .01 else "1%未満", 16, ds.INK, "left")
        return draw
    movie.scene("3. デコーダーが、最初の1文字を選ぶ", "次に来る文字の確率を、全ての候補について計算し、いちばん高いものを書きます。", write(0, 0), 1.0, 5.5, poster=False)
    movie.scene("4. 書いた文字を読み直し、次の1文字を選ぶ", "書いた文字を入力に加えて、同じ計算を繰り返します。1文字ずつ、左から右へ進みます。", write(1, 9), 13.0, 1.5, poster=True)
    movie.scene("5. 「終わり」の印が選ばれたら、完成", "出力の長さは、あらかじめ決めておかなくてかまいません。モデル自身が、終わる場所を決めます。", write(10, 10), 1.0, 4.5)
    return movie.close()


def embedding(path):
    model, tok, _ = demo.load()
    table = model.p["embedding"].data
    place = tf.positional_encoding(64, 64)
    movie = Movie(path)
    chars = [*demo.SOURCE]
    show = 12

    def number(fig, p):
        ax = canvas(fig)
        note(ax, 13, 6.7, "語彙（使える文字の一覧）", 16, ds.INK)
        for r, i in enumerate([4, 5, *[tok.index[c] for c in "345R"]]):
            y = 5.8 - .95 * r
            box(ax, 12.2, y, 1.3, .75, f"{i}番", ds.PALE, 16)
            name = tok.tokens[i]
            box(ax, 13.9, y, 1.3, .75, "空白" if name == " " else name, GRAY, 18)
        for i, c in enumerate(chars):
            y = 5.8 - i * 1.0
            box(ax, 2, y, 1, .8, c, GRAY, 20)
            q = part(p, .1 * i, .1 * i + .4)
            arrow(ax, (2.7, y), (2.7 + 2 * q + .1, y), alpha=q)
            box(ax, 5.7, y, 1.5, .8, f"{tok.index[c]}番", ds.PALE, 18, q)
    movie.scene("1. 文字を、番号に置き換える", f"コンピューターは文字を直接計算できないので、一覧表の番号に直します。\nこの例の一覧には、{len(tok.tokens)}種類が載っています。", number)

    def lookup(fig, p):
        ax = canvas(fig)
        q = part(p, .15, .8)
        for i, c in enumerate(chars):
            y = 5.8 - i * 1.0
            box(ax, 1.3, y, .9, .8, c, GRAY, 20)
            box(ax, 3.1, y, 1.4, .8, f"{tok.index[c]}番", ds.PALE, 18)
            arrow(ax, (4, y), (5.1, y), alpha=q)
            if q:
                strip(ax, 8.3, y, table[tok.index[c], :show] * 8, .45, .6, 2, q)
                note(ax, 11.3, y, "…", 20, alpha=q)
        note(ax, 13.6, 4.8, "同じ文字は\nいつも同じ数の列", 18, ds.INK, alpha=part(p, .8, 1))
        ax.plot([11.9, 12.3, 12.3, 11.9], [3.8, 3.8, 1.8, 1.8], color=ds.ORANGE, lw=2.5, alpha=part(p, .8, 1))
        note(ax, 13.9, 2.8, "2つの「.」は\n区別できない", 18, ds.INK, alpha=part(p, .8, 1))
    movie.scene("2. 番号を、数の列（ベクトル）に置き換える", "番号ごとに、64個の数の列を1本ずつ持っています。数の中身は、学習で決まります。\n図は先頭の12個です。", lookup, 3, 4)

    def order(fig, p):
        ax = canvas(fig)
        q = part(p, .1, .7)
        for row, (word, mean, y) in enumerate((("R5.3.4", "2023年3月4日", 5.4), ("R4.3.5", "2022年3月5日", 2.6))):
            for i, c in enumerate(word):
                box(ax, 1.4 + i, y, .85, .85, c, WARM if i in (1, 5) else GRAY, 22)
            note(ax, 9.6, y, "= " + mean, 22, ds.INK)
        note(ax, 13.7, 4.0, "使っている文字は\n全く同じ", 18, ds.INK, alpha=q)
    movie.scene("3. このままでは、文字の順番が伝わらない", "同じ文字でも、並ぶ順番が違えば意味が変わります。ところがTransformerは全ての文字を\n同時に読むので、順番を別に教える必要があります。", order, 2, 5)

    def waves(fig, p):
        ax = fig.add_axes([.07, .27, .52, .56])
        x = np.linspace(0, 30, 600)
        for k, (i, color) in enumerate(((0, ds.BLUE), (8, ds.ORANGE), (16, "#00866b"))):
            ax.plot(x, np.sin(x / 10000 ** (i / 64)) - 2.6 * k, color=color, lw=2.5)
            ax.text(30.4, -2.6 * k, f"{i + 1}番目の数", color=ds.INK, va="center", fontsize=14)
        pos = min(30, round(p * 12))
        ax.axvline(pos, color=ds.INK, lw=1.5, ls="--")
        for k, i in enumerate((0, 8, 16)):
            ax.scatter(pos, np.sin(pos / 10000 ** (i / 64)) - 2.6 * k, s=90, color=ds.INK, zorder=5)
        ax.set(xlim=(0, 30), xlabel="文字の位置（左から何番目か）", yticks=[])
        ax2 = fig.add_axes([.76, .2, .2, .66])
        ax2.axis("off")
        ax2.set(xlim=(0, 1), ylim=(0, 1))
        ax2.text(.5, .97, f"位置 {pos} の数の列", ha="center", fontsize=17)
        for r, v in enumerate(place[pos, :20]):
            ax2.add_patch(Rectangle((.35, .88 - r * .044), .3, .044, fc=SIGNED(.5 + v / 2), ec="#b8b8b8", lw=.8))
    movie.scene("4. 位置ごとに違う数の列を、波で作る", "速い波と遅い波を何本も用意し、その位置での高さを並べます。\n時計の秒針・分針・時針の組み合わせで、時刻が1つに決まるのと同じ考え方です。", waves, 7, 2.5)

    def total(fig, p):
        ax = canvas(fig)
        note(ax, 3.1, 6.85, "文字の数の列", 17, ds.INK)
        note(ax, 8.2, 6.85, "位置の数の列", 17, ds.INK)
        note(ax, 13.3, 6.85, "合計", 17, ds.INK)
        q = part(p, .3, .9)
        for i, c in enumerate(chars):
            y = 6.0 - i * 1.02
            hot = c == "."
            box(ax, .6, y, .8, .8, c, WARM if hot else GRAY, 20)
            a, b = table[tok.index[c], :show] * 8, place[i, :show]
            strip(ax, 3.3, y, a, .32, .6, 2)
            note(ax, 5.75, y, "+", 24)
            strip(ax, 8.2, y, b, .32, .6, 1.4)
            note(ax, 10.7, y, "=", 24)
            if q:
                strip(ax, 13.3, y, a + b, .32, .6, 2.4, q)
    movie.scene("5. 文字の列と位置の列を、足し合わせる", "2つの「.」は、文字の列は同じでも、位置の列が違うので、合計が別のものになります。\nこの合計が、最初の層への入力です。", total, 3, 4.5, poster=True)
    return movie.close()


WORDS = ["猫が", "魚を", "食べた"]
Q = np.array([[0.4, 1.0], [0.9, 0.6], [1.6, 0.4]])
K = np.array([[1.2, 0.2], [1.8, 0.8], [0.1, 1.2]])
V = np.array([[1.0, 0.2, 0.0], [0.1, 1.0, 0.3], [0.0, 0.2, 1.0]])


def attention(path):
    movie = Movie(path)
    raw = Q @ K.T
    scaled = raw / np.sqrt(2)
    weight = tf.softmax(scaled)
    result = weight @ V
    colors = {"Q": WARM, "K": ds.PALE, "V": "#c9efe5"}

    def pair(v):
        return "(" + ", ".join(f"{x:.1f}" for x in v) + ")"

    def roles(fig, p):
        ax = canvas(fig)
        heads = (("Q", "クエリ：何を探しているか", 4.9), ("K", "キー：自分は何者か", 9.0), ("V", "バリュー：渡す中身", 13.2))
        for k, (name, text, x) in enumerate(heads):
            q = part(p, .1 + .25 * k, .35 + .25 * k)
            note(ax, x, 6.6, text, 17, ds.INK, alpha=q)
            for i in range(3):
                box(ax, x, 5.2 - 1.7 * i, 3.2, .95, pair({"Q": Q, "K": K, "V": V}[name][i]), colors[name], 19, q)
        for i, w in enumerate(WORDS):
            box(ax, 1.4, 5.2 - 1.7 * i, 1.9, 1, w, GRAY, 22)
    movie.scene("1. 単語ごとに、3種類の数の列を作る", "Q（クエリ）・K（キー）・V（バリュー）です。計算を追いやすいように、\nこの動画だけは、手で決めた小さな数を使います。", roles, 3.5, 4.5)

    def dot(fig, p):
        ax = canvas(fig)
        box(ax, 2.2, 3.6, 3.0, 1.6, f"「食べた」のQ\n{pair(Q[2])}", colors["Q"], 18)
        for i, w in enumerate(WORDS):
            y = 5.8 - 2.2 * i
            q = part(p, .1 + .28 * i, .35 + .28 * i)
            arrow(ax, (3.9, 3.6), (5.0, y), alpha=q)
            box(ax, 6.6, y, 3.0, 1.35, f"「{w}」のK\n{pair(K[i])}", colors["K"], 17, q)
            note(ax, 8.5, y, f"{Q[2, 0]:.1f}×{K[i, 0]:.1f} + {Q[2, 1]:.1f}×{K[i, 1]:.1f}  =", 18, ds.INK, "left", q)
            box(ax, 14.2, y, 1.6, 1, f"{raw[2, i]:.2f}", GRAY, 22, q)
    movie.scene("2. QとKを掛け合わせ、相性の点数を出す", "同じ場所の数どうしを掛けて、全部足します（内積）。向きが似ているほど、点数が高くなります。\n「食べた」は、「魚を」との相性がいちばん良くなりました。", dot, 4.5, 4)

    def soft(fig, p):
        ax = canvas(fig)
        for x, t, a in ((3.4, "点数", 1), (7.1, "√2 で割る", part(p, .05, .3)), (11.8, "ソフトマックスで割合にする", part(p, .4, .7))):
            note(ax, x, 6.6, t, 18, ds.INK, alpha=a)
        for i, w in enumerate(WORDS):
            y = 5.3 - 1.7 * i
            box(ax, 1.2, y, 1.7, .95, w, GRAY, 20)
            box(ax, 3.4, y, 1.6, .95, f"{raw[2, i]:.2f}", GRAY, 20)
            q, r = part(p, .05, .3), part(p, .4, .9)
            arrow(ax, (4.4, y), (6.0, y), alpha=q)
            box(ax, 7.1, y, 1.6, .95, f"{scaled[2, i]:.2f}", GRAY, 20, q)
            arrow(ax, (8.1, y), (9.0, y), alpha=part(p, .4, .6))
            if r:
                ax.add_patch(Rectangle((9.3, y - .35), 7 * weight[2, i] * r, .7, color=ds.ORANGE if i == 1 else "#b8b8b8", zorder=3))
                note(ax, 9.45 + 7 * weight[2, i] * r, y, f"{weight[2, i]:.0%}", 20, ds.INK, "left", part(p, .8, 1))
    movie.scene("3. 点数を、合計100%の割合に直す", "点数が大きくなりすぎないように √2（ベクトルの長さ2の平方根）で割ってから、割合にします。\nこの割合が「どこに、どれだけ注意を向けるか」です。", soft, 4, 4)

    def mix(fig, p):
        ax = canvas(fig)
        for i, w in enumerate(WORDS):
            y = 5.9 - 1.5 * i
            q = part(p, .15 * i, .15 * i + .3)
            box(ax, 1.3, y, 1.7, .95, w, GRAY, 20)
            box(ax, 3.7, y, 1.7, .95, f"{weight[2, i]:.0%}", WARM if i == 1 else GRAY, 20)
            note(ax, 4.95, y, "×", 22)
            box(ax, 7.0, y, 3.3, .95, pair(V[i]), colors["V"], 19)
            note(ax, 9.05, y, "=", 22, alpha=q)
            box(ax, 11.6, y, 4.2, .95, "(" + ", ".join(f"{v:.2f}" for v in weight[2, i] * V[i]) + ")", GRAY, 19, q)
        q = part(p, .6, .9)
        ax.plot([9.4, 13.8], [2.1, 2.1], color=ds.INK, lw=1.5, alpha=q)
        note(ax, 8.0, 1.25, "縦に全部足す", 17, ds.INK, alpha=q)
        box(ax, 11.6, 1.25, 4.2, 1.05, "(" + ", ".join(f"{v:.2f}" for v in result[2]) + ")", "#ffffff", 21, q, edge=ds.ORANGE)
    movie.scene("4. 割合のとおりに、中身（V）を混ぜる", "割合を掛けて足すと、「魚を」の中身を多めに含んだ、新しい「食べた」の数の列ができます。\n「何を食べたか」が、「食べた」の列に入りました。", mix, 4, 4.5, poster=True)

    def every(fig, p):
        ax = canvas(fig)
        rows = 1 + min(2, int(p * 3))
        grid(ax, weight[:rows], 5.2, 5.6, 2.0, WORDS, None, 2, size=18, h=1.4)
        for i in range(rows):
            box(ax, 3.7, 5.6 - 1.4 * (i + .5), 2.1, .9, WORDS[i], GRAY, 18)
        note(ax, 8.2, 6.75, "見られる側（K）", 16)
        note(ax, 1.4, 3.5, "見る側（Q）", 16)
        note(ax, 13.6, 3.5, "横に足すと\nどの行も 1.00", 17, ds.INK, alpha=part(p, .85, 1))
    movie.scene("5. 全ての単語で、同時に行う", "どの単語も、自分の質問で全員を見ます。結果は1枚の表（行列）になり、\nまとめて一度に計算できます。順番待ちがないので、速く学習できます。", every, 3, 4.5)
    return movie.close()


def heads(path):
    model, tok, _ = demo.load()
    seen, _, memory = demo.look(model, tok)
    cross = seen["decoder.1.cross"]
    movie = Movie(path)
    hue = [ds.PALE, WARM, "#c9efe5", "#e6e0f5"]

    def cut(fig, p):
        ax = canvas(fig)
        q = part(p, .2, .8)
        note(ax, 8, 6.7, "1文字分の数の列（64個のうち16個を描いています）", 17, ds.INK)
        for h in range(4):
            x = 8 + (h - 1.5) * (1.72 + 2.0 * q)
            strip(ax, x, 5.7 - 2.0 * q, memory[1, h * 16:h * 16 + 4], .43, .7, 1.6)
            box(ax, x, 2.1, 2.9, 1.0, f"ヘッド{h + 1}\n16個ずつ", hue[h], 17, part(p, .6, .9))
    movie.scene("1. 数の列を、4つに分ける", "Q・K・Vを、それぞれ専用の重みで変換してから、4本の短い列に分けます。\n論文では、512個の数を8本に分けています。", cut)

    # ヘッドの見方がいちばん分かれる文字を、最後に見せる
    spread = [np.ptp(cross[:, k], axis=0).sum() for k in range(10)]
    last = int(np.argmax(spread))
    order = [k for k in range(10) if k != last] + [last]
    h, d = 4, 64
    value = (memory @ model.p["decoder.1.cross.V"].data).reshape(-1, h, d // h).transpose(1, 0, 2)
    parts = (cross @ value)[:, last]
    mixed = parts.reshape(-1) @ model.p["decoder.1.cross.O"].data

    def view(fig, p):
        ax = canvas(fig)
        k = order[min(9, int(p * 9.99))]
        note(ax, 8, 6.75, f"{k + 1}文字目の「{OUT[k]}」を書くときに、入力のどこを見たか", 19, ds.INK)
        for h in range(4):
            y = 5.55 - 1.35 * h
            box(ax, 1.6, y, 2.3, .9, f"ヘッド{h + 1}", hue[h], 18)
            for j, t in enumerate(IN):
                v = cross[h, k, j]
                box(ax, 4.2 + 1.55 * j, y, 1.3, 1.0, t, SHARE(v), 20, ink="white" if v > .62 else ds.INK, edge="#d8d8d8")
    movie.scene("2. ヘッドごとに、違うところを見る", "色が濃いほど、強く注目しています。学習したモデルの実際の値です。\n4つとも同じ場所を見る文字もあれば、最後の例のように分かれる文字もあります。", view, 14, 2.5, poster=True)

    def join(fig, p):
        ax = canvas(fig)
        q = part(p, .1, .6)
        for h in range(4):
            x = 8 + (h - 1.5) * (3.72 - 2.0 * q)
            box(ax, x, 5.9, 1.65 if q > .5 else 2.6, .9, f"ヘッド{h + 1}", hue[h], 14)
            strip(ax, x, 4.7, parts[h, :4], .43, .7, np.abs(parts).max() * .7)
        arrow(ax, (8, 4.1), (8, 3.2), alpha=part(p, .6, .8))
        box(ax, 8, 2.6, 8.2, 1, "専用の重みを掛けて、情報を混ぜ合わせる", GRAY, 16, part(p, .6, .8))
        q = part(p, .8, 1)
        if q:
            arrow(ax, (8, 2.0), (8, 1.3))
            strip(ax, 8, .8, mixed[:16], .43, .7, np.abs(mixed).max() * .7, q)
    movie.scene("3. 横につなぎ、もとの長さに戻す", "4つの見方をつなげると、もとと同じ長さの列に戻ります。\n1つの平均的な見方では失われる情報を、別々に残せます。", join, 3, 4)
    return movie.close()


def mask(path):
    model, tok, _ = demo.load()
    seen, _, _ = demo.look(model, tok)
    movie = Movie(path)
    row = ["始", *demo.TARGET]

    def shift(fig, p):
        ax = canvas(fig)
        q = part(p, .3, .8)
        note(ax, 1.4, 4.9, "デコーダーに\n入れる文字", 16, ds.INK)
        note(ax, 1.4, 1.9, "当てる文字", 16, ds.INK)
        for i in range(11):
            x = 3.4 + 1.15 * i
            box(ax, x, 4.9, .95, .95, row[i], ds.PALE if i else WARM, 20)
            arrow(ax, (x, 4.2), (x, 2.6), alpha=q)
            box(ax, x, 1.9, .95, .95, OUT[i], GRAY, 20, q)
    movie.scene("1. 学習では、正解を1つずらして入れる", "「始」を入れたら「2」、「2」まで入れたら「0」…と、次の1文字を当てる問題を\n11問同時に解かせます。", shift, 3, 4.5)

    small = seen["decoder.0.self"].mean(0)[:6, :6]
    names = row[:6]

    def cheat(fig, p):
        ax = canvas(fig)
        grid(ax, np.zeros((6, 6)), 4.2, 6.1, 1.05, names, names, h=.92, size=17)
        q = part(p, .2, .6)
        for i in range(6):
            for j in range(i + 1, 6):
                if q:
                    ax.add_patch(Rectangle((4.2 + j * 1.05, 6.1 - (i + 1) * .92), 1.05, .92, fc=WARM, ec="#d0d0d0", alpha=q, zorder=4))
        note(ax, 13.2, 4.6, "オレンジの部分は\nまだ書いていない文字", 18, ds.INK, alpha=q)
        note(ax, 13.2, 2.6, "見えてしまうと\n答えを写すだけになる", 18, ds.INK, alpha=part(p, .7, 1))
        note(ax, 1.9, 3.3, "見る側", 16)
    movie.scene("2. ただし、先の文字が見えてはいけない", "本番では、まだ書いていない文字は存在しません。\n学習のときも、自分より右の文字を見えなくする必要があります。", cheat, 3, 4)

    def hide(fig, p):
        ax = canvas(fig)
        q = part(p, .45, .85)
        for i in range(6):
            for j in range(6):
                x, y = 4.2 + (j + .5) * 1.05, 6.1 - (i + .5) * .92
                blocked = j > i
                fill = SHARE(small[i, j] * q)
                ax.add_patch(Rectangle((x - .525, y - .46), 1.05, .92, fc="#f3f3f3" if blocked else fill, ec="#d0d0d0", zorder=3))
                t = ("−∞" if q < .5 else "0") if blocked else (f"{small[i, j]:.2f}" if q > .5 else "点数")
                note(ax, x, y, t, 15, "white" if not blocked and small[i, j] * q > .62 else ("#8a8a8a" if blocked else ds.INK))
        for i, t in enumerate(names):
            note(ax, 4.2 + (i + .5) * 1.05, 6.4, t, 18, ds.INK)
            note(ax, 3.8, 6.1 - (i + .5) * .92, t, 18, ds.INK)
        note(ax, 13.3, 4.6, "点数を −∞ にすると\n割合はちょうど 0 になる", 18, ds.INK)
        note(ax, 13.3, 2.4, "残りの文字だけで\n合計が 1 になる", 18, ds.INK, alpha=q)
    movie.scene("3. 点数を −∞ にして、割合を0にする", "これが「マスク」です。数字は、学習したモデルの1つめの層の、4ヘッドの平均です。", hide, 3.5, 4.5, poster=True)

    cross = seen["decoder.1.cross"].mean(0)

    def look(fig, p):
        ax = canvas(fig)
        rows = 1 + min(10, int(p * 11))
        grid(ax, cross[:rows], 4.6, 6.35, 1.15, IN, OUT[:rows], h=.56, size=15)
        note(ax, 2.6, 3.3, "これから\n書く文字", 16)
        note(ax, 14.4, 4.6, "日を書くときは\n入力の後ろのほうを\n見ている", 17, ds.INK, alpha=part(p, .9, 1))
    movie.scene("4. 書く文字ごとに、入力の必要な場所を見る", "デコーダーのもう1つの注意では、入力の全体を見られます。\n年・月・日と書き進むにつれて、見る場所が移っていきます（4ヘッドの平均）。", look, 6, 4)
    return movie.close()


def layers(path):
    model, tok, _ = demo.load()
    source, _ = demo.ids_of(tok)
    p0 = "encoder.0"
    x = model.enter(source)
    y = model.multi_head(f"{p0}.self", x, x, np.zeros((1, 1, 1, 7), bool))
    a, b = x.data[0, 1], y.data[0, 1]
    total = a + b
    normal = model.add_norm(f"{p0}.self", x, y).data[0, 1]
    plain = (total - total.mean()) / total.std()
    after = model.add_norm(f"{p0}.self", x, y)
    inner = np.maximum(0, after.data[0, 1] @ model.p[f"{p0}.ffn.W1"].data + model.p[f"{p0}.ffn.b1"].data)
    ffn = model.feed_forward(f"{p0}.ffn", after).data[0, 1]
    movie = Movie(path)

    def residual(fig, p):
        ax = canvas(fig)
        q = part(p, .3, .7)
        for yy, v, t, alpha in ((5.8, a, "もとの列", 1), (3.9, b, "注意の結果", q), (1.5, total, "足した列", part(p, .7, 1))):
            note(ax, 1.5, yy, t, 18, ds.INK, alpha=alpha)
            if alpha:
                strip(ax, 9.3, yy, v[:16], .72, .85, 3, alpha)
        note(ax, 9.3, 4.85, "+", 26, alpha=q)
        note(ax, 9.3, 2.7, "=", 26, alpha=part(p, .7, 1))
    movie.scene("1. もとの列に、注意の結果を足す（残差接続）", "置き換えるのではなく、足します。もとの情報が消えず、\n注意は「何を付け加えるか」だけを学べばよくなります。「5」の列の先頭16個です。", residual, 3, 4.5)

    def norm(fig, p):
        q = part(p, .2, .8)
        now = total * (1 - q) + plain * q
        ax = fig.add_axes([.08, .24, .62, .58])
        ax.bar(range(64), now, color=[ds.BLUE if v > 0 else ds.ORANGE for v in now], width=.8)
        ax.axhline(now.mean(), color=ds.INK, lw=1.5, ls="--")
        ax.set(ylim=(-8, 8), xlabel="64個の数", xticks=[])
        fig.text(.74, .66, f"平均　　　{abs(round(float(now.mean()), 2)) * np.sign(round(float(now.mean()), 2)) + 0:.2f}", fontsize=21)
        fig.text(.74, .56, f"ばらつき　{now.std():.2f}", fontsize=21)
        fig.text(.74, .40, "平均0、ばらつき1に\nそろう", fontsize=18, alpha=part(p, .85, 1), linespacing=1.5)
    movie.scene("2. 数の大きさをそろえる（層正規化）", "足し算を繰り返すと、数が大きくなったり偏ったりします。平均を引き、ばらつきで割って整えます。\nこのあと、学習で決まる倍率と足し算で微調整します。", norm, 3, 4.5)

    def feed(fig, p):
        ax = canvas(fig)
        note(ax, 1.4, 5.9, "64個", 18, ds.INK)
        strip(ax, 8.5, 5.9, after.data[0, 1][:16], .4, .7, 2)
        q = part(p, .15, .5)
        arrow(ax, (8.5, 5.4), (8.5, 4.2), alpha=q)
        note(ax, 9.0, 4.8, "重みを掛けて、256個に広げる\n負の数は、0にする（ReLU）", 15, ha="left", alpha=q)
        if q:
            for r in range(2):
                strip(ax, 8.5, 3.75 - .5 * r, inner[r * 32:r * 32 + 32], .36, .45, 3, q)
        note(ax, 1.3, 3.5, "256個\n（図は64個）", 17, ds.INK, alpha=q)
        q = part(p, .6, .95)
        arrow(ax, (8.5, 2.9), (8.5, 1.8), alpha=q)
        note(ax, 9.0, 2.35, "重みを掛けて、64個に戻す", 15, ha="left", alpha=q)
        note(ax, 1.4, 1.3, "64個", 18, ds.INK, alpha=q)
        if q:
            strip(ax, 8.5, 1.3, ffn[:16], .4, .7, 2, q)
    movie.scene("3. 1文字ずつ、集めた情報を加工する（全結合層）", "注意が「情報を集める」係なら、こちらは「集めた情報を考える」係です。\nほかの文字は見ません。全ての文字に、同じ重みを使います。", feed, 4, 4.5)

    def stack(fig, p):
        ax = canvas(fig)
        for n in range(2):
            y = 1.35 + 3.0 * n
            q = part(p, .1 + .4 * n, .4 + .4 * n)
            box(ax, 5.6, y, 5.6, .8, "マルチヘッド注意", WARM, 18, q)
            box(ax, 5.6, y + .8, 5.6, .55, "足して、そろえる", "#fff3c9", 14, q)
            box(ax, 5.6, y + 1.55, 5.6, .8, "全結合層", ds.PALE, 18, q)
            box(ax, 5.6, y + 2.3, 5.6, .55, "足して、そろえる", "#fff3c9", 14, q)
            note(ax, 1.6, y + 1.1, f"{n + 1}層目", 19, ds.INK, alpha=q)
        note(ax, 5.6, .5, "文字の列 + 位置の列", 16)
        note(ax, 12.4, 4.0, "どの層も、入口と出口の\n長さが同じ（64個）\n\nだから、同じ形の層を\n何段でも積み重ねられる", 18, ds.INK, alpha=part(p, .8, 1))
    movie.scene("4. 同じ形の層を、積み重ねる", "この例は2層、論文は6層です。前の層がまとめた情報を、次の層がさらにまとめ直します。", stack, 3, 4.5, poster=True)
    return movie.close()


def training(path):
    _, tok, log = demo.load()
    saved, history = log["saved"], log["history"]
    step, _, valid, rate = map(np.array, zip(*history))
    movie = Movie(path)

    def start(fig, p):
        ax = canvas(fig)
        box(ax, 3, 4, 3.4, 1.2, demo.SOURCE, GRAY, 26)
        arrow(ax, (5, 4), (7.2, 4))
        out = saved[0]["out"] or "（何も書かない）"
        box(ax, 11.2, 5, 7.2, 1.2, out, WARM, 24, part(p, .2, .6))
        note(ax, 11.2, 6.1, "学習前のモデルの出力", 17, alpha=part(p, .2, .6))
        box(ax, 11.2, 2.3, 7.2, 1.2, demo.TARGET, ds.PALE, 24, part(p, .6, 1))
        note(ax, 11.2, 3.4, "正解", 17, alpha=part(p, .6, 1))
    movie.scene("1. はじめは、でたらめな文字を書く", "モデルの中の約23万5千個の数（重み）は、最初はくじ引きで決めた値です。\n当然、正しく書けません。", start, 2, 4)

    def miss(fig, p):
        ax = canvas(fig)
        q = part(p, .15, .85)
        note(ax, 4.2, 6.7, "正解の文字に付けた確率", 17, ds.INK)
        for i, v in enumerate((.02, .25, .90)):
            y = 5.4 - 1.8 * i
            ax.add_patch(Rectangle((1.6, y - .4), 5.5, .8, fc="#f2f2f2", zorder=2))
            ax.add_patch(Rectangle((1.6, y - .4), 5.5 * v, .8, fc=ds.BLUE, zorder=3))
            note(ax, .8, y, f"{v:.0%}", 19, ds.INK)
            arrow(ax, (7.6, y), (8.7, y), alpha=q)
            loss = -np.log(v)
            if q:
                ax.add_patch(Rectangle((9.2, y - .4), 1.2 * loss * q, .8, fc=ds.ORANGE, zorder=3))
                note(ax, 9.4 + 1.2 * loss * q, y, f"{loss:.2f}", 19, ds.INK, "left", part(p, .8, 1))
        note(ax, 11.2, 6.7, "誤差（小さいほど良い）", 17, ds.INK, alpha=q)
    movie.scene("2. 正解に付けた確率が低いほど、大きな罰にする", "確率の対数にマイナスを付けたものを誤差とします（交差エントロピー）。\n自信を持って間違えると、罰が急に大きくなります。", miss, 3, 4.5)

    def pace(fig, p):
        ax = fig.add_axes([.12, .25, .53, .58])
        t = np.arange(1, 4001)
        lr = 64 ** -.5 * np.minimum(t ** -.5, t * 600 ** -1.5)
        n = max(2, int(4000 * part(p, 0, .9)))
        ax.plot(t[:n], lr[:n], color=ds.BLUE, lw=3)
        ax.axvline(600, color=ds.SUB, ls="--", lw=1.2)
        ax.set(xlim=(0, 4000), ylim=(0, .0056), xlabel="重みを直した回数（歩）", ylabel="1回に直す大きさ")
        ax.set_yticks([0, .0025, .005])
        fig.text(.69, .70, "はじめの600歩\n少しずつ大きく直す", fontsize=18, linespacing=1.5)
        fig.text(.69, .48, "そのあと\nだんだん小さく直す", fontsize=18, linespacing=1.5, alpha=part(p, .5, .7))
    movie.scene("3. 誤差が減る向きに、全ての重みを少し直す", "直す大きさ（学習率）は、助走をつけてから、ゆっくり下げます。\n論文と同じ式です。論文では、助走は4,000歩です。", pace, 3, 4)

    def grow(fig, p):
        k = min(len(saved) - 1, int(p * len(saved) * .999))
        now = saved[k]
        ax = fig.add_axes([.10, .25, .42, .55])
        on = step <= max(now["step"], step[0])
        ax.plot(step, valid, color="#e0e0e0", lw=2)
        ax.plot(step[on], valid[on], color=ds.BLUE, lw=3)
        ax.scatter(step[on][-1], valid[on][-1], s=90, color=ds.ORANGE, zorder=5)
        ax.set(xlabel="重みを直した回数（歩）", ylabel="検証データの誤差", ylim=(0, max(valid) * 1.08))
        fig.text(.58, .76, f"{now['step']:,}歩", fontsize=26)
        for r, s in enumerate(saved[:k + 1]):
            good = s["out"] == demo.TARGET
            fig.text(.58, .68 - .058 * r, f"{s['step']:>5,}歩", fontsize=16, color=ds.SUB)
            fig.text(.68, .68 - .058 * r, (s["out"][:9] + "…" if len(s["out"]) > 10 else s["out"] or "（空）"), fontsize=18, color=ds.INK, weight="bold" if good else "normal")
            fig.text(.86, .68 - .058 * r, "正解" if good else "不正解", fontsize=15, color=ds.BLUE if good else ds.SUB)
    movie.scene("4. 繰り返すうちに、形から先に覚えていく", f"「{demo.SOURCE}」に対する、その時点の出力です。まず「数字とハイフンの並び」を覚え、\nそのあと、中身が合ってきます。", grow, 10, 4, poster=True)

    def focus(fig, p):
        ax = canvas(fig)
        k = min(len(saved) - 1, int(p * len(saved) * .999))
        grid(ax, np.array(saved[k]["cross"]), 5.0, 6.35, 1.0, IN, OUT, h=.56, size=15)
        note(ax, 2.4, 5.4, f"{saved[k]['step']:,}歩", 26, ds.INK)
        note(ax, 2.4, 3.2, "縦：書く文字\n横：入力の文字", 16)
        note(ax, 14.0, 3.6, "はじめは、どこも\n同じように見ている\n↓\n必要な場所に\n集中していく", 17, ds.INK)
    movie.scene("5. 「どこを見るか」も、学習で身につく", "誰も「月を書くときは、ここを見なさい」とは教えていません。\n正しく書けるように重みを直した結果、見る場所が決まってきます。", focus, 8, 4)
    return movie.close()


def beam(path):
    movie = Movie(path)
    tree = {"": {"A": .6, "B": .4}, "A": {"C": .4, "D": .35}, "B": {"E": .9, "F": .1}}
    spot = {"": (1.6, 3.6), "A": (5.6, 5.3), "B": (5.6, 1.9), "AC": (10.0, 6.2), "AD": (10.0, 4.4), "BE": (10.0, 2.8), "BF": (10.0, 1.0)}

    def draw(ax, shown, hot=(), values=()):
        for a, nexts in tree.items():
            for b, v in nexts.items():
                k = a + b
                if k not in shown:
                    continue
                on = k in hot
                (x0, y0), (x1, y1) = spot[a], spot[k]
                arrow(ax, (x0 + .75, y0), (x1 - .75, y1), ds.ORANGE if on else "#c4c4c4", 4 if on else 2)
                note(ax, (x0 + x1) / 2, (y0 + y1) / 2 + .42, f"{v:.0%}", 17, ds.INK)
        for k, (x, y) in spot.items():
            if k == "" or k in shown:
                box(ax, x, y, 1.4, .95, k[-1] if k else "始", WARM if k in hot or not k else GRAY, 20)
        for k in values:
            a, b = k
            note(ax, 11.0, spot[k][1], f"{tree[''][a]:.1f} × {tree[a][b]:.2f} = {tree[''][a] * tree[a][b]:.2f}", 18, ds.INK, "left")

    def greedy(fig, p):
        ax = canvas(fig)
        shown = {"A", "B"} | ({"AC", "AD"} if p > .45 else set())
        draw(ax, shown, {"A"} | ({"AC"} if p > .7 else set()), ["AC"] if p > .7 else [])
    movie.scene("1. いつも確率1位を選ぶと、損をすることがある", "最初に60%の「A」を選ぶと、その先はどれも確率が低く、文全体の確率は0.24になりました。\n（この場面と次の場面の確率は、説明用に決めた値です）", greedy, 3.5, 4)

    def wide(fig, p):
        ax = canvas(fig)
        shown = {"A", "B"} | ({"AC", "AD", "BE", "BF"} if p > .4 else set())
        done = p > .65
        draw(ax, shown, {"B", "BE"} if done else {"A", "B"}, ["AC", "AD", "BE", "BF"] if done else [])
    movie.scene("2. 上位の候補を何本か残して、先まで比べる", "2本とも残しておけば、「B→E」のほうが文全体では良い（0.36）と分かります。\nこれがビームサーチです。論文は4本を残します。", wide, 3.5, 4.5, poster=True)

    def length(fig, p):
        ax = canvas(fig)
        rows = (("短い文（5トークン）", 5, -2.0), ("長い文（10トークン）", 10, -2.4))
        note(ax, 7.0, 6.4, "確率の対数", 17, ds.INK)
        note(ax, 10.2, 6.4, "長さによる割り算", 17, ds.INK)
        note(ax, 13.8, 6.4, "最後の点数", 17, ds.INK)
        got = [v / ((5 + n) / 6) ** .6 for _, n, v in rows]
        for i, (t, n, v) in enumerate(rows):
            y = 4.8 - 2.0 * i
            q = part(p, .3, .8)
            box(ax, 3, y, 5.0, 1.1, t, GRAY, 18)
            note(ax, 7.0, y, f"{v:.1f}", 22, ds.INK)
            note(ax, 10.2, y, f"÷ {((5 + n) / 6) ** .6:.2f}", 22, ds.INK, alpha=q)
            box(ax, 13.8, y, 2.2, 1.1, f"{got[i]:.2f}", WARM if got[i] == max(got) else GRAY, 22, q)
        note(ax, 8, .9, "0に近いほど良い点数", 16, alpha=part(p, .8, 1))
    movie.scene("3. 長い文が不利にならないように、点数を直す", "確率は掛けるほど小さくなるので、そのままでは短い文ばかりが選ばれます。\nそこで、長さに応じた数（この式では0.6乗）で割ります。", length, 3, 4.5)
    return movie.close()


if __name__ == "__main__":
    if not os.environ.get("DS_VIDEO_CHILD"):
        demo.load()  # 並列に作り始める前に、1度だけ学習しておく
    build({"overview": overview, "embedding": embedding, "attention": attention, "heads": heads, "mask": mask,
           "layers": layers, "training": training, "beam": beam}, Path(__file__).resolve().parents[1] / "assets")
