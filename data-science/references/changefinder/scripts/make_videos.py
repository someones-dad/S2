"""ChangeFinderの解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

BOX = [0.08, 0.25, 0.86, 0.57]


def detect(path):
    import numpy as np
    from analyze import change_score, quiet_copies

    rng = np.random.default_rng(3)
    n = 400
    x = np.concatenate([rng.normal(50, 2, 240), rng.normal(59, 2, 160)])
    x[130] += 17
    z = (x - np.median(x)) / x.std()
    first, second = (v[0] for v in change_score(z))
    limit = float(np.quantile(change_score(quiet_copies(z, 2, rng, 200))[1][:, 50:].max(1), .95))
    hit = 50 + int(np.argmax(second[50:] > limit))

    def raw(fig, p):
        ax = fig.add_axes(BOX)
        k = max(2, int(n * ease(p)))
        ax.plot(x[:k], color=ds.BLUE, lw=2)
        if p == 1:
            ax.annotate("一瞬の外れ", (130, x[130]), xytext=(150, 70), fontsize=18, arrowprops={"arrowstyle": "->", "lw": 2})
            ax.annotate("ここから水準が変わった", (240, 57), xytext=(150, 43.5), fontsize=18, color=ds.ORANGE, arrowprops={"arrowstyle": "->", "lw": 2, "color": ds.ORANGE})
        ax.set(xlim=(0, n), ylim=(41, 74), xlabel="時点", ylabel="振動の大きさ")

    def learn(fig, p):
        ax = fig.add_axes(BOX)
        now = 60 + int(120 * p)
        ax.plot(range(now), x[:now], color=ds.BLUE, lw=2)
        w = .98 ** np.arange(now)[::-1]
        for i in range(max(0, now - 90), now):
            ax.scatter([i], [x[i]], s=45, color=ds.BLUE, alpha=float(w[i]) * .8, lw=0)
        past = x[:now - 1]
        c = np.average(past, weights=w[1:])
        s = np.sqrt(np.average((past - c) ** 2, weights=w[1:]))
        ax.errorbar([now + 3], [c], yerr=[2 * s], color=ds.ORANGE, lw=4, capsize=8, marker="o", ms=9)
        ax.text(now + 9, c, "次の値の予想", color=ds.ORANGE, fontsize=17, va="center")
        ax.set(xlim=(0, 260), ylim=(41, 74), xlabel="時点", ylabel="振動の大きさ")

    def stages(fig, p):
        for i, (v, name, color) in enumerate(((x, "元の値", ds.BLUE), (np.clip(first, None, 30), "1段目の点数（1時点ごとの意外さ）", "#8a8a8a"), (second, "2段目の点数（続く意外さ）", ds.ORANGE))):
            ax = fig.add_axes([.07, .645 - i * .205, .88, .14])
            k = max(52, int(n * part(p, i * .28, i * .28 + .4)))
            j = np.arange(n) >= (50 if i else 0)
            ax.plot(np.arange(n)[j & (np.arange(n) < k)], v[j & (np.arange(n) < k)], color=color, lw=2)
            ax.set(xlim=(0, n), yticks=[], xticks=[], ylim=(v[j].min() - .1 * np.ptp(v[j]), v[j].max() + .15 * np.ptp(v[j])))
            ax.set_title(name, loc="left", fontsize=15, color=color, pad=3)
            if i == 2 and p == 1:
                ax.axhline(limit, color=ds.INK, ls="--", lw=1.5)

    def found(fig, p):
        ax = fig.add_axes(BOX)
        ax.plot(x, color=ds.BLUE, lw=2)
        ax.axvspan(0, 50, color="#eeeeee", lw=0)
        ax.text(25, 71.5, "学習中", ha="center", fontsize=15, color=ds.SUB)
        ax.axvline(240, color=ds.ORANGE, lw=4)
        ax.text(236, 71.5, "変化の始まり", color=ds.ORANGE, ha="right", fontsize=18)
        ax.axvline(hit, color=ds.INK, lw=2, ls="--")
        ax.text(hit + 4, 71.5, f"検知した時点（{hit - 240}時点後）", fontsize=18)
        ax.set(xlim=(0, n), ylim=(41, 74), xlabel="時点", ylabel="振動の大きさ")

    assert 240 <= hit < 270 and second[50:235].max() < limit
    m = Movie(path)
    m.scene("1. 一瞬の外れと、続く変化を見分けたい", "機械の振動の記録です。130時点目の1回だけの外れは見逃してよく、\n240時点目からの変化は、早く知りたいところです。", raw, 3, 5)
    m.scene("2. 新しい値を見るたびに学び、次を予想する", "古い値の影響を少しずつ忘れながら、いまのふだんの範囲を学び続けます。\n予想から外れた値ほど、「意外さ」の点数が高くなります。", learn, 6, 2.5)
    m.scene("3. 点数をならして、もう一度学ばせる", "1段目では、一瞬の外れにも高い点数が付きます。その点数をならしてから、もう一度\n意外さを測ると、続いている変化だけが残ります。破線を超えたら変化とみなします。", stages, 6, 6, poster=True)
    m.scene("4. 変化を、少し遅れて知らせる", "続いていると分かるまで待つため、知らせは少し遅れます。\nその代わり、一瞬の外れでは騒ぎません。", found, .1, 5.5)
    return m.close()


if __name__ == "__main__":
    build({"detect": detect}, Path(__file__).resolve().parents[1] / "assets")
