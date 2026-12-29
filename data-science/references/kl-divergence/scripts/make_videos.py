"""カルバック・ライブラー情報量の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

BOX = [0.08, 0.25, 0.86, 0.57]


def bars(path):
    import numpy as np
    from analyze import divergence

    names = ["10代", "20代", "30代", "40代", "50代〜"]
    p0, q0 = np.array([.10, .30, .30, .20, .10]), np.array([.25, .35, .20, .13, .07])
    term = q0 * np.log(q0 / p0)
    kl, back = term.sum(), (p0 * np.log(p0 / q0)).sum()
    rng = np.random.default_rng(3)
    null = divergence(rng.multinomial(300, p0, 4000), rng.multinomial(300, p0, 4000))
    edge = np.percentile(null, 95)

    def pair(fig, p):
        ax = fig.add_axes(BOX)
        i, t = np.arange(5), ease(p)
        ax.bar(i - .2, p0, .38, color="#bdbdbd", label="先月の客")
        ax.bar(i + .2, p0 + (q0 - p0) * t, .38, color=ds.BLUE, label="今月の客")
        ax.set_xticks(i, names)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_ylim(0, .42)
        ax.legend(frameon=False, fontsize=17)

    def ratio(fig, p):
        ax = fig.add_axes(BOX)
        k = int(5 * p + 1e-9)
        ax.axis("off")
        ax.set(xlim=(0, 10), ylim=(-.3, 5.8))
        for c, h in zip((.6, 2.3, 4.0, 6.2, 8.8), ("年代", "先月", "今月", "今月 ÷ 先月 の対数", "今月の割合を掛ける")):
            ax.text(c, 5.4, h, ha="center", fontsize=16, color=ds.SUB)
        for i in range(k):
            y = 4.5 - i * .9
            for c, v in zip((.6, 2.3, 4.0, 6.2, 8.8), (names[i], f"{p0[i]:.0%}", f"{q0[i]:.0%}", f"{np.log(q0[i] / p0[i]):+.2f}", f"{term[i]:+.3f}")):
                ax.text(c, y, v, ha="center", fontsize=20, color=ds.ORANGE if c == 8.8 else ds.INK)
        if p == 1:
            ax.plot([7.4, 10], [.5, .5], color=ds.INK, lw=1.5)
            ax.text(8.8, -.1, f"合計 {kl:.3f}", ha="center", fontsize=23, color=ds.ORANGE)

    def ways(fig, p):
        ax = fig.add_axes([.36, .3, .56, .45])
        ax.barh([1, 0], np.array([kl, back]) * ease(p), color=[ds.BLUE, "#bdbdbd"], height=.5)
        ax.set_yticks([1, 0], ["先月から見た今月", "今月から見た先月"])
        ax.grid(axis="y", visible=False)
        for y, v in ((1, kl), (0, back)):
            if p == 1:
                ax.text(v + .002, y, f"{v:.3f}", va="center", fontsize=20)
        ax.set(xlim=(0, kl * 1.25), xlabel="KL情報量", ylim=(-.5, 1.5))

    def chance(fig, p):
        ax = fig.add_axes(BOX)
        k = max(20, int(4000 * ease(p)))
        ax.hist(null[:k], np.linspace(0, .16, 65), color="#cfcfcf", weights=np.full(k, 1 / k))
        ax.axvline(edge, color=ds.INK, ls="--", lw=2)
        ax.text(edge + .002, .16, f"偶然の95%はここまで {edge:.3f}", fontsize=17)
        ax.axvline(kl, color=ds.ORANGE, lw=4)
        ax.text(kl - .002, .11, f"実際の値 {kl:.3f}", ha="right", fontsize=19, color=ds.ORANGE)
        ax.set(xlabel="同じ分布から300人ずつ選んだときの、KL情報量", yticks=[], xlim=(0, .16), ylim=(0, .2))

    m = Movie(path)
    m.scene("1. 2つの分布は、どれだけ違うのか", "先月と今月の、客の年代の割合です。今月は10代と20代が増えました。\nこの違いを、1つの数で表します。", pair, 3, 4, poster=True)
    m.scene("2. 割合の比の対数に、重みを掛けて足す", "増えた年代はプラス、減った年代はマイナスになります。今月の割合を重みにして足すと、\n必ず0以上の数になります。2つが同じ分布なら、ちょうど0です。", ratio, 5, 5.5)
    m.scene("3. 見る向きで、値が変わる", "どちらを基準にするかで値が違うため、「距離」ではありません。\n基準（ふつうは過去のデータや学習データ）を決めて使います。", ways, 2, 5)
    m.scene("4. 偶然でも出る大きさと比べる", "同じ分布から選んだ2組でも、ちょうど0にはなりません。偶然の範囲を超えていれば、\n分布が本当に変わったと考えます。", chance, 3, 5)
    return m.close()


if __name__ == "__main__":
    build({"bars": bars}, Path(__file__).resolve().parents[1] / "assets")
