"""AUCの解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from ranking import curve, delong  # noqa: E402
from video_kit import Movie, build, ease  # noqa: E402

GRAY = "#9a9a9a"


def pairs(path):
    import numpy as np

    yes = np.array([.92, .81, .74, .55, .38])          # 解約した人の確率
    no = np.array([.78, .60, .44, .31, .22, .10])      # 続けた人の確率
    win = yes[:, None] > no[None]
    y, score = np.r_[np.ones(5, int), np.zeros(6, int)], np.r_[yes, no]
    auc = float(delong(y, score[:, None])[0][0])
    assert abs(auc - win.mean()) < 1e-12

    def board(fig, p):
        ax = fig.add_axes([.2, .22, .5, .58])
        done = int(round(30 * p))
        for k in range(30):
            i, j = divmod(k, 6)
            if k < done:
                ax.add_patch(ds.setup_plot().Rectangle((j + .04, i + .04), .92, .92, color=ds.BLUE if win[i, j] else "#d9d9d9", lw=0))
                ax.text(j + .5, i + .5, "勝ち" if win[i, j] else "負け", ha="center", va="center", fontsize=15, color="white" if win[i, j] else ds.INK)
        ax.set_xticks(np.arange(6) + .5, [f"{v:.2f}" for v in no])
        ax.set_yticks(np.arange(5) + .5, [f"{v:.2f}" for v in yes])
        ax.set(xlim=(0, 6), ylim=(5, 0), xlabel="続けた6人の確率", ylabel="解約した5人の確率")
        ax.yaxis.labelpad = 14
        ax.grid(False)
        fig.text(.76, .6, f"勝ち {int(win.ravel()[:done].sum())} / {done}", fontsize=24, color=ds.BLUE)
        if done == 30:
            fig.text(.76, .48, f"{int(win.sum())} ÷ 30\n= {auc:.2f}", fontsize=26, color=ds.INK, linespacing=1.6, va="center")

    cut, wrong, found = curve(y, score)

    def area(fig, p):
        ax = fig.add_axes([.12, .24, .4, .58])
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="空振りの割合（続けた6人）", ylabel="見つけた割合（解約した5人）")
        total = 0
        # 点数の低い側から、続けた人1人ぶんの柱を積む。柱の高さは、その人より上にいる解約者の割合
        for j in range(6):
            height = win[:, j].mean()
            grow = min(1, max(0, p * 6 - j))
            for i in range(int(round(height * 5))):
                ax.add_patch(ds.setup_plot().Rectangle((j / 6 + .004, i / 5 + .005), 1 / 6 - .008, .19, color="#8dbdf1", alpha=grow, lw=0))
            total += int(round(height * 5)) if grow == 1 else 0
        ax.plot(wrong, found, color=ds.BLUE, lw=5)
        ax.set_xticks(np.arange(7) / 6, [f"{i}/6" for i in range(7)])
        fig.text(.6, .6, f"曲線の下のマス {total}個", fontsize=24, color=ds.BLUE)
        if p == 1:
            fig.text(.6, .47, f"全部で30マス\n面積 = {total} ÷ 30 = {total / 30:.2f}", fontsize=24, linespacing=1.6, va="center")

    def order(fig, p):
        t = ease(p)
        after = .02 + .1 * score ** 2  # 並び順は同じまま、確率だけが小さくなる
        now = score * (1 - t) + after * t
        ax = fig.add_axes([.16, .3, .78, .36])
        ax.scatter(now, np.where(y == 1, .68, .32), s=230, color=np.where(y == 1, ds.ORANGE, GRAY), lw=0, alpha=.8)
        ax.set_yticks([.32, .68], ["続けた人", "解約した人"])
        ax.set(xlim=(-.02, 1.02), ylim=(0, 1), xlabel="モデルが出した、解約する確率")
        ax.grid(False)
        fig.text(.16, .77, f"AUC {delong(y, now[:, None])[0][0]:.2f}", fontsize=26, color=ds.BLUE, va="center")
        fig.text(.4, .77, f"予測した確率の平均 {now.mean():.0%}（実際に解約した割合 {y.mean():.0%}）", fontsize=20, va="center")

    rng = np.random.default_rng(3)
    draws = {}
    for n in (20, 400):
        label = np.r_[np.ones(n // 2, int), np.zeros(n // 2, int)]
        draws[n] = np.array([delong(label, (label + rng.normal(size=n))[:, None])[0][0] for _ in range(600)])
    whole = 0.7602  # 2つの山の差が1標準偏差のときの、本当のAUC

    def chance(fig, p):
        k = max(5, int(600 * ease(p)))
        for i, (n, v) in enumerate(draws.items()):
            ax = fig.add_axes([.08 + .46 * i, .25, .4, .5])
            ax.hist(v[:k], np.arange(.3, 1.02, .02), color=ds.BLUE if i else ds.ORANGE)
            ax.axvline(whole, color=ds.INK, lw=2, ls="--")
            ax.axvline(.5, color=GRAY, lw=2)
            ax.set(yticks=[], xlabel="AUC", xlim=(.3, 1), ylim=(0, 110 if not i else 330))
            low, high = np.percentile(v, [2.5, 97.5])
            ax.set_title(f"{n}件で測る: 95%は {low:.2f}〜{high:.2f}", fontsize=18, loc="left")

    m = Movie(path)
    m.scene("1. 1人ずつ組にして、点数を比べる", "解約した人の点数が高ければ勝ちです。5人×6人の30組すべてで比べます。\n勝った割合が、AUCです。", board, 6, 4, poster=True)
    m.scene("2. その割合は、ROC曲線の下の面積と同じ", "勝った組を1マスとして積むと、ちょうど曲線の下が埋まります。\n全部勝てば面積は1、半分しか勝てなければ0.5です。", area, 5, 5)
    m.scene("3. 見ているのは、並び順だけ", "並び順を変えずに確率だけを小さくしても、AUCは同じです。\n確率そのものが正しいかは、AUCでは分かりません。", order, 4, 5)
    m.scene("4. 件数が少ないと、偶然で大きく動く", "本当のAUCが0.76（破線）のモデルを、何度も測り直した結果です。\n20件では、まぐれで0.9を超えることもあります。必ず95%区間と一緒に見ます。", chance, 4, 5)
    return m.close()


if __name__ == "__main__":
    build({"pairs": pairs}, Path(__file__).resolve().parents[1] / "assets")
