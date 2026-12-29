"""ROC曲線の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from ranking import curve  # noqa: E402
from video_kit import Movie, build, ease  # noqa: E402

GRAY = "#9a9a9a"


def threshold(path):
    import numpy as np
    from scipy import stats

    # 20人分の、予測した確率と実際の結果（1 = 解約した）
    score = np.array([.95, .91, .86, .82, .78, .71, .66, .61, .55, .52, .47, .42, .38, .33, .29, .24, .18, .13, .08, .04])
    y = np.array([1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    cut, wrong, found = curve(y, score)
    a, b = int(y.sum()), int((1 - y).sum())

    def people(ax, line):
        ax.scatter(score, np.where(y == 1, .68, .32), s=210, color=np.where(y == 1, ds.ORANGE, GRAY), alpha=np.where(score >= line, 1, .3), lw=0, zorder=3)
        ax.axvline(line, color=ds.BLUE, lw=3)
        ax.axvspan(line, 1.02, color=ds.PALE, alpha=.45, lw=0, zorder=0)
        ax.set(xlim=(-.02, 1.02), ylim=(0, 1), xlabel="モデルが出した、解約する確率")
        ax.set_yticks([.32, .68], ["続けた人", "解約した人"])
        ax.grid(False)

    def cutting(fig, p):
        ax = fig.add_axes([.14, .25, .8, .42])
        line = .9 - .4 * ease(p)
        people(ax, line)
        hit, miss = int(((score >= line) & (y == 1)).sum()), int(((score >= line) & (y == 0)).sum())
        fig.text(.14, .79, f"しきい値 {line:.2f}", fontsize=22, color=ds.BLUE, va="center")
        fig.text(.4, .79, f"見つけた {hit}人 / {a}人", fontsize=22, color=ds.ORANGE, va="center")
        fig.text(.7, .79, f"空振り {miss}人 / {b}人", fontsize=22, color=ds.SUB, va="center")

    def drawing(fig, p):
        line = 1.0 - 1.0 * p
        people(fig.add_axes([.13, .27, .38, .5]), line)
        ax = fig.add_axes([.62, .25, .31, .55])
        k = int((cut >= line).sum())
        ax.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=2)
        ax.plot(wrong[:k], found[:k], color=ds.BLUE, lw=4)
        ax.scatter([wrong[k - 1]], [found[k - 1]], s=130, color=ds.BLUE, zorder=4)
        ax.set(xlim=(-.03, 1.03), ylim=(-.03, 1.03), xlabel="空振りの割合", ylabel="見つけた割合")

    def apart(fig, p):
        gap = 2.6 * ease(p)
        z = np.linspace(-4, 7, 400)
        ax = fig.add_axes([.06, .27, .46, .5])
        for m, color in ((0, GRAY), (gap, ds.ORANGE)):
            ax.fill_between(z, stats.norm.pdf(z, m), color=color, alpha=.55, lw=0)
        ax.set(yticks=[], ylim=(0, .5), xlim=(-4, 7), xticks=[], xlabel="点数　（灰: 続けた人　オレンジ: 解約した人）")
        ax = fig.add_axes([.62, .25, .31, .55])
        x, h = stats.norm.sf(z), stats.norm.sf(z, gap)
        ax.fill_between(x, h, color=ds.PALE, alpha=.7, lw=0)
        ax.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=2)
        ax.plot(x, h, color=ds.BLUE, lw=4)
        ax.set(xlim=(-.03, 1.03), ylim=(-.03, 1.03), xlabel="空振りの割合", ylabel="見つけた割合")

    def choose(fig, p):
        # 見逃しの損失を、空振りの1倍から10倍まで上げる
        weight = 10 ** ease(p)
        loss = weight * (1 - found) * a + wrong * b
        i = int(loss.argmin())
        ax = fig.add_axes([.1, .25, .36, .57])
        ax.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=2)
        ax.plot(wrong, found, color=ds.BLUE, lw=4)
        ax.scatter([wrong[i]], [found[i]], s=260, color=ds.ORANGE, zorder=4)
        ax.set(xlim=(-.03, 1.03), ylim=(-.03, 1.04), xlabel="空振りの割合", ylabel="見つけた割合")
        for row, (text, color) in enumerate(((f"見逃し1人の損失は、空振りの {weight:.0f}倍", ds.INK), (f"損失が最小のしきい値　{cut[i]:.2f}", ds.BLUE),
                                             (f"見つける　{round(found[i] * a)}人 / {a}人", ds.ORANGE), (f"空振り　{round(wrong[i] * b)}人 / {b}人", ds.SUB))):
            fig.text(.54, .72 - .12 * row, text, fontsize=22, color=color, va="center")

    m = Movie(path)
    m.scene("1. 確率の、どこから上を「解約しそう」とするか", "線より右の人に連絡します。線を左へ動かすほど、解約する人を多く見つけますが、\n続けるはずの人への空振りも増えます。", cutting, 5, 4)
    m.scene("2. 線を端から端まで動かした跡が、ROC曲線", "縦が「見つけた割合」、横が「空振りの割合」です。解約した人を通るたびに上へ、\n続けた人を通るたびに右へ進みます。", drawing, 8, 4, poster=True)
    m.scene("3. 2つの山が離れるほど、左上へふくらむ", "山が重なっていれば、曲線は破線の上です。これは、くじ引きと同じ成績です。\n山が離れるほど、空振りを出さずに見つけられます。", apart, 5, 4)
    m.scene("4. どこで切るかは、間違いの重さで決める", "見逃しの損失が大きいほど、線を下げて多く拾うのが得になります。\n曲線は選択肢の一覧で、どれを選ぶかは仕事の都合で決まります。", choose, 5, 5)
    return m.close()


if __name__ == "__main__":
    build({"threshold": threshold}, Path(__file__).resolve().parents[1] / "assets")
