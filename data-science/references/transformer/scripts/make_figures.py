"""解説の静止図を作る。

例: python make_figures.py          （全て）
    python make_figures.py scale    （1枚だけ）
"""
from __future__ import annotations

import sys
from pathlib import Path

import demo
import ds_common as ds
import model as tf
from make_videos import GRAY, IN, OUT, SHARE, SIGNED, WARM, arrow, box, note, strip

import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

OUTDIR = Path(__file__).resolve().parents[1] / "assets"
GREEN, YELLOW = "#c9efe5", "#fff3c9"
plt = ds.setup_plot()
plt.rcParams.update({"font.size": 14})


def page(w, h):
    fig = plt.figure(figsize=(w * .75, h * .75), dpi=130)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    return fig, ax


def structure():
    """論文の図1にあたる全体図を、日本語で描き直したもの。"""
    fig, ax = page(16, 15.2)

    def frame(x, y, w, h, text, tx):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.1", fc="#fafafa", ec="#a0a0a0", lw=1.5, zorder=1))
        note(ax, tx, y + h / 2, text, 14, ds.INK)
    frame(1.9, 4.2, 5.0, 4.6, "同じ層を\n6回\n重ねる", .9)
    frame(9.1, 4.2, 5.0, 6.9, "同じ層を\n6回\n重ねる", 15.1)
    for x, name, side in ((4.4, "入力の文", "エンコーダー（読む係）"), (11.6, "ここまでに書いた文", "デコーダー（書く係）")):
        box(ax, x, .6, 4.2, .8, name, GRAY, 15)
        arrow(ax, (x, 1.0), (x, 1.45))
        box(ax, x, 1.85, 4.2, .8, "① 埋め込み（文字→数の列）", ds.PALE, 13)
        arrow(ax, (x, 2.25), (x, 2.65))
        box(ax, x, 3.05, 4.2, .8, "② 位置の情報を足す", ds.PALE, 13)
        arrow(ax, (x, 3.45), (x, 4.75))
    note(ax, 4.4, 9.5, "エンコーダー（読む係）", 17, ds.INK, weight="bold")

    def block(x, y, text, color, cross=False):
        """本体、足してそろえる、残差の矢印の組。"""
        box(ax, x, y, 3.7, .8, text, color, 13)
        arrow(ax, (x, y + .4), (x, y + .75))
        box(ax, x, y + 1.05, 3.7, .6, "④ 足して、そろえる", YELLOW, 12)
        left = x - 2.2
        ax.plot([x, left, left], [y - .6, y - .6, y + 1.05], color="#b0b0b0", lw=2, zorder=2)
        arrow(ax, (left, y + 1.05), (x - 1.85, y + 1.05), "#b0b0b0", 2)
    block(4.4, 5.15, "③ マルチヘッド自己注意", WARM)
    arrow(ax, (4.4, 6.5), (4.4, 6.98))
    block(4.4, 7.38, "⑤ 全結合層", GREEN)
    block(11.6, 5.15, "⑥ マスク付き自己注意", WARM)
    arrow(ax, (11.6, 6.5), (11.6, 6.98))
    block(11.6, 7.38, "⑦ 入力を見る注意", WARM)
    arrow(ax, (11.6, 8.73), (11.6, 9.21))
    block(11.6, 9.61, "⑤ 全結合層", GREEN)
    ax.plot([4.4, 4.4], [8.73, 9.1], color=ds.ORANGE, lw=3, zorder=2)
    ax.plot([4.4, 7.95, 7.95], [9.1, 9.1, 7.38], color=ds.ORANGE, lw=3, zorder=2)
    arrow(ax, (7.95, 7.38), (9.72, 7.38), ds.ORANGE, 3)
    note(ax, 7.97, 6.6, "読んだ結果を渡す\n（KとVになる）", 13, ds.INK)
    arrow(ax, (11.6, 10.96), (11.6, 11.85))
    box(ax, 11.6, 12.25, 4.2, .8, "⑧ 文字ごとの点数を出す", ds.PALE, 13)
    arrow(ax, (11.6, 12.65), (11.6, 13.05))
    box(ax, 11.6, 13.45, 4.2, .8, "⑨ 確率に直す（ソフトマックス）", ds.PALE, 12)
    arrow(ax, (11.6, 13.85), (11.6, 14.25))
    box(ax, 11.6, 14.65, 4.2, .8, "次に来る文字の確率", GRAY, 15)
    note(ax, 11.3, 11.6, "デコーダー（書く係）", 17, ds.INK, "right", weight="bold")
    return fig


def path():
    """1文字ずつ順に読む方法と、注意で直接見る方法の違い。"""
    fig, ax = page(16, 7.4)
    words = ["猫が", "庭で", "昨日", "見つけた", "魚を", "食べた"]
    for y, title in ((6.9, "以前の方法（再帰型）：となりから順に、伝言していく"), (3.3, "Transformer：どの単語も、直接見に行ける")):
        note(ax, .3, y, title, 16, ds.INK, "left", weight="bold")
    xs = [1.5 + 2.55 * i for i in range(6)]
    for i, (x, w) in enumerate(zip(xs, words)):
        box(ax, x, 5.2, 1.9, .9, w, WARM if i in (0, 5) else GRAY, 16)
        box(ax, x, .8, 1.9, .9, w, WARM if i in (0, 5) else GRAY, 16)
        if i < 5:
            arrow(ax, (x + .95, 5.2), (xs[i + 1] - .95, 5.2), ds.ORANGE, 3)
            note(ax, x + 1.27, 5.65, f"{i + 1}回", 12)
            arrow(ax, (x, 1.3), (xs[5] - .3 + .12 * i, 1.35), ds.ORANGE if i == 0 else "#c4c4c4", 3 if i == 0 else 1.8, rad=-.22)
    note(ax, 8, 4.25, "「猫が」の情報が「食べた」に届くまで5回かかり、途中で薄れやすい。順番待ちなので、同時に計算できない", 13)
    return fig


def scale():
    """√d_k で割らないと、割合が1つに偏り、直す手がかり（微分）が消える。"""
    rng = np.random.default_rng(0)
    dims = [4, 16, 64, 256, 512]
    top, slope = {}, {}
    for divide in (False, True):
        for d in dims:
            q, k = rng.normal(size=(4000, 1, d)), rng.normal(size=(4000, 10, d))
            s = (q @ k.swapaxes(1, 2))[:, 0] / (np.sqrt(d) if divide else 1)
            w = tf.softmax(s)
            top[divide, d] = w.max(1).mean()
            slope[divide, d] = (w * (1 - w)).sum(1).mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=130)
    for ax, data, title in ((axes[0], top, "いちばん大きい割合（10単語のとき）"), (axes[1], slope, "直す手がかりの大きさ（微分）")):
        for divide, color, name in ((False, ds.ORANGE, "割らない"), (True, ds.BLUE, "割る")):
            v = [data[divide, d] for d in dims]
            ax.plot(range(5), v, color=color, lw=2.5, marker="o", ms=7)
            ax.text(4.12, v[-1], name, va="center", fontsize=13)
        ax.set_xticks(range(5), dims)
        ax.set(xlabel="QとKの長さ", ylim=(0, 1), xlim=(-.2, 4.9))
        ax.set_title(title, loc="left", fontsize=14)
    fig.tight_layout(w_pad=3)
    return fig


def shapes():
    """行列の形がどう変わるか（論文の大きさ、10単語の文）。"""
    fig, ax = page(16, 5.6)

    def block(x, w, h, name, size, color, y=2.9):
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=color, ec="#9a9a9a", lw=1.2))
        note(ax, x, y, name, 19, ds.INK)
        note(ax, x, y - h / 2 - .4, size, 14, ds.INK)
    note(ax, .3, 5.2, "10単語の文、1つのヘッドの場合（縦 × 横）", 15, ds.INK, "left")
    block(1.7, 2.2, 1.5, "Q", "10 × 64", WARM)
    note(ax, 3.2, 2.9, "×", 24)
    block(4.4, 1.5, 2.2, "Kᵀ", "64 × 10", ds.PALE)
    note(ax, 5.7, 2.9, "→", 24)
    block(7.1, 1.5, 1.5, "割合", "10 × 10", "#f3f3f3")
    note(ax, 7.1, 4.5, "√64 = 8 で割って\nソフトマックス", 13)
    note(ax, 8.6, 2.9, "×", 24)
    block(10.3, 2.2, 1.5, "V", "10 × 64", GREEN)
    note(ax, 12.1, 2.9, "→", 24)
    block(13.9, 2.2, 1.5, "結果", "10 × 64", GRAY)
    note(ax, 8, .5, "「何単語 × 何単語」の表ができるので、文の長さが2倍になると、割合の表は4倍の大きさになる", 14)
    return fig


def position():
    """位置の数の列と、位置どうしの近さ。"""
    pe = tf.positional_encoding(50, 128)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=130, gridspec_kw={"width_ratios": [1.45, 1]})
    im = axes[0].imshow(pe, cmap=SIGNED, vmin=-1, vmax=1, aspect="auto")
    axes[0].set(xlabel="数の列の何番目か（128個のとき）", ylabel="文字の位置")
    axes[0].set_title("位置ごとの数の列（1行が1つの位置）", loc="left", fontsize=14)
    axes[0].grid(False)
    fig.colorbar(im, ax=axes[0], pad=.02, ticks=[-1, 0, 1])
    near = pe @ pe[25]
    axes[1].plot(near / near.max(), color=ds.BLUE, lw=2.5)
    axes[1].axvline(25, color=ds.SUB, ls="--", lw=1.2)
    axes[1].set(xlabel="文字の位置", ylim=(0, 1.05))
    axes[1].set_title("位置25との似かた（1が同じ）", loc="left", fontsize=14)
    fig.tight_layout(w_pad=2)
    return fig


def three():
    """3か所の注意で、Q・K・Vがどこから来るか。"""
    fig, ax = page(16, 6.4)
    parts = (("エンコーダーの自己注意", "入力の文字", "入力の文字", "入力どうしの\n関係をつかむ", None),
             ("デコーダーのマスク付き自己注意", "書いた文字", "書いた文字", "ここまでの出力の\n流れをつかむ", "自分より右は見ない"),
             ("入力を見る注意", "書いた文字", "入力の文字", "次の文字に必要な\n入力を探す", None))
    for i, (name, q, kv, goal, extra) in enumerate(parts):
        x = 2.75 + 5.25 * i
        ax.add_patch(FancyBboxPatch((x - 2.35, .35), 4.7, 5.7, boxstyle="round,pad=.1", fc="#fafafa", ec="#cfcfcf", lw=1.2))
        note(ax, x, 5.55, name, 15, ds.INK, weight="bold")
        box(ax, x - 1.15, 4.3, 2.0, 1.2, f"Q\n{q}", WARM, 14)
        box(ax, x + 1.15, 4.3, 2.0, 1.2, f"K と V\n{kv}", ds.PALE, 14)
        arrow(ax, (x - 1.15, 3.65), (x - .4, 2.75))
        arrow(ax, (x + 1.15, 3.65), (x + .4, 2.75))
        box(ax, x, 2.3, 2.2, .8, "注意", GRAY, 15)
        note(ax, x, 1.3, goal, 14, ds.INK)
        if extra:
            note(ax, x, .55, extra, 12)
    return fig


def attend():
    """学習したモデルの、エンコーダーとデコーダーの注意（ヘッド別）。"""
    model, tok, _ = demo.load()
    seen, _, _ = demo.look(model, tok)
    fig, axes = plt.subplots(2, 4, figsize=(12, 8.6), dpi=120, gridspec_kw={"height_ratios": [1, 1.45]})
    for h in range(4):
        for r, (key, ys) in enumerate((("encoder.0.self", IN), ("decoder.1.cross", OUT))):
            ax = axes[r, h]
            ax.imshow(seen[key][h], cmap=SHARE, vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(7), IN)
            ax.set_yticks(range(len(ys)), ys)
            ax.grid(False)
            ax.set_title(f"ヘッド{h + 1}", fontsize=14)
    axes[0, 0].set_ylabel("見る側（入力）")
    axes[1, 0].set_ylabel("これから書く文字")
    for ax in axes.ravel():
        ax.set_xlabel("見られる側（入力）", fontsize=12)
    fig.tight_layout(h_pad=2.5)
    return fig


def smooth():
    """ラベル平滑化。10種類の文字のとき。"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=130, sharey=True)
    for ax, e, title in ((axes[0], 0, "ふつうの正解"), (axes[1], .1, "平滑化した正解（ε = 0.1）")):
        v = np.full(10, e / 10)
        v[3] += 1 - e
        ax.bar(range(10), v, color=[ds.ORANGE if i == 3 else "#a8a8a8" for i in range(10)], width=.7)
        ax.set_xticks(range(10), range(10))
        ax.set(xlabel="文字", ylim=(0, 1.15))
        ax.set_title(title, loc="left", fontsize=14)
        ax.text(3, v[3] + .03, f"{v[3]:.2f}", ha="center")
        if e:
            ax.text(7, .05, "ほかの文字にも 0.01 ずつ", ha="center", fontsize=13)
    axes[0].set_ylabel("目標の確率")
    fig.tight_layout(w_pad=2)
    return fig


def rate():
    """論文の設定での学習率。"""
    t = np.arange(1, 100001)
    lr = 512 ** -.5 * np.minimum(t ** -.5, t * 4000 ** -1.5)
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=130)
    ax.plot(t, lr * 1e4, color=ds.BLUE, lw=2.5)
    ax.axvline(4000, color=ds.SUB, ls="--", lw=1.2)
    ax.text(5500, 7.1, f"4,000歩で最大（{lr.max():.5f}）", fontsize=14, va="center")
    ax.set(xlim=(0, 100000), ylim=(0, 8), xlabel="重みを直した回数（歩）", ylabel="学習率（1万分の1）")
    ax.set_xticks(range(0, 100001, 20000), [f"{v:,}" for v in range(0, 100001, 20000)])
    fig.tight_layout()
    return fig


def family():
    """Transformerから生まれた3つの型。"""
    fig, ax = page(16, 6.6)
    data = (("両方を使う", True, True, "翻訳・要約・書き換え", "この論文、T5 など"), ("エンコーダーだけ", True, False, "文章の分類・検索", "BERT など"),
            ("デコーダーだけ", False, True, "文章の続きを書く・対話", "GPT など"))
    for i, (name, enc, dec, use, example) in enumerate(data):
        x = 2.75 + 5.25 * i
        note(ax, x, 6.0, name, 17, ds.INK, weight="bold")
        for dx, on, t, color in ((-1.15, enc, "読む係", ds.PALE), (1.15, dec, "書く係", WARM)):
            box(ax, x + dx, 4.0, 2.0, 2.4, t if on else "なし", color if on else "#f7f7f7", 16, ink=ds.INK if on else "#9a9a9a")
        if enc and dec:
            arrow(ax, (x - .15, 4.0), (x + .15, 4.0), ds.ORANGE, 3)
        note(ax, x, 2.0, use, 15, ds.INK)
        note(ax, x, 1.2, example, 14)
    return fig


FIGURES = {f.__name__: f for f in (structure, path, scale, shapes, position, three, attend, smooth, rate, family)}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]().savefig(OUTDIR / f"{name}.png")
        print("作成しました:", f"{name}.png")
