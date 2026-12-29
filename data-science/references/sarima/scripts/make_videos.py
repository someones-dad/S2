"""SARIMAの解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py          （全て）
    python make_videos.py seasonal    （1本だけ）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
import arima  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

import numpy as np  # noqa: E402

LEFT, RIGHT, WIDE = [0.07, 0.24, 0.40, 0.58], [0.56, 0.24, 0.40, 0.58], [0.07, 0.24, 0.89, 0.58]
WEEK = np.array([-9, -7, -4, 0, 5, 13, 2.])


def sales(n, seed):
    """週の形を持ち、数日続く好調・不調がある売上。"""
    rng = np.random.default_rng(seed)
    wave, e = np.zeros(n), rng.normal(0, 2.2, n)
    for t in range(1, n):
        wave[t] = .75 * wave[t - 1] + e[t]
    return 80 + .12 * np.arange(n) + np.tile(WEEK, n // 7 + 1)[:n] + wave


ORDER = (1, 0, 0, 0, 1, 1)  # 直近の動きを1日分、週の差、先週の外れ


def seasonal(path):
    n, ahead, first = 140, 14, 98
    y = sales(n, 4)
    x, z = np.arange(n), np.arange(n, n + ahead)
    gap = y[7:] - y[:-7]
    model = arima.fit(y, ORDER, 7, True)
    future = arima.forecast(y, model, ahead)
    copy = np.tile(y[-7:], 2)
    low, high = np.quantile(arima.forecast(y, model, ahead, np.random.default_rng(0), 3000), [.1, .9], axis=1)
    bottom, top = y[first:].min() - 5, max(high.max(), y[first:].max()) + 5

    def base(fig, end=n, spot=WIDE, k=n):
        ax = fig.add_axes(spot)
        ax.plot(x[first:k], y[first:k], color=ds.SUB, lw=2.5, marker="o", ms=5)
        ax.set(xlim=(first - 1, end), ylim=(bottom, top), xlabel="日")
        ax.set_title("1日の売上（万円）", loc="left", fontsize=16, color=ds.SUB)
        return ax

    def one(fig, p):
        ax = base(fig, k=first + max(2, int(ease(p) * (n - first))))
        if p >= 1:
            peak = [i for i in range(first, n) if i % 7 == 5]
            ax.scatter(peak, y[peak], s=170, color=ds.ORANGE, zorder=5)

    def two(fig, p):
        ax = base(fig, spot=LEFT)
        t = first + 7 + int(part(p, 0, 1) * (n - first - 8))
        ax.annotate("", (t, y[t]), (t - 7, y[t - 7]), arrowprops=dict(arrowstyle="->", color=ds.ORANGE, lw=3))
        ax.scatter([t - 7, t], y[[t - 7, t]], s=110, color=ds.ORANGE, zorder=5)
        ax = fig.add_axes(RIGHT)
        seen = np.arange(first + 7, t + 1)
        ax.bar(seen, y[seen] - y[seen - 7], color=ds.BLUE, width=.75)
        ax.axhline(0, color=ds.SUB, lw=1)
        ax.set(xlim=(first - 1, n), ylim=(-19, 19), xlabel="日")
        ax.set_title("先週の同じ曜日との差（万円）", loc="left", fontsize=16, color=ds.SUB)

    def three(fig, p):
        k = max(1, int(part(p, 0, .8) * ahead))
        ax = base(fig, n + ahead)
        ax.axvspan(n - .5, n + ahead, color="#f5f5f5", lw=0, zorder=0)
        ax.plot(z, copy, color="#a8a8a8", lw=2.5, ls=":", label="先週の値をそのまま使う")
        ax.plot(z[:k], future[:k], color=ds.ORANGE, lw=4, marker="s", ms=6, label="SARIMAの予測")
        if p > .85:
            ax.fill_between(z, low, high, color="#9dc8f7", alpha=.7 * part(p, .85, 1), lw=0, zorder=0)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False, fontsize=15)

    m = Movie(path)
    m.scene("1. 曜日の形と、数日続く好不調が重なっている", "オレンジは土曜です。毎週高くなりますが、その高さは、その時々の好調・不調で変わります。", one, 3.5, 3.5)
    m.scene("2. 先週の同じ曜日と比べる", "7日前との差を取ると、曜日の形が消え、増え方と好不調だけが残ります。\n差がプラスの日の翌日は、またプラスになりやすいことが見えてきます。", two, 5, 3.5)
    m.scene("3. 曜日の形に、直近の動きを上乗せする", "先週の値に、直近の好不調の続きと、先週の外れの修正を加えて予測します。\n青い帯は、8割が入ると見込まれる範囲です。", three, 4, 5, poster=True)
    return m.close()


def compare(path):
    """同じ過去の時点に立って、周期を扱わない型と比べる。"""
    n, ahead = 210, 7
    y = sales(n, 21)
    starts = [n - ahead * k for k in range(8, 0, -1)]
    plain = {o: arima.forecast(y[:o], arima.fit(y[:o], (1, 1, 1, 0, 0, 0), 7, False), ahead) for o in starts}
    ours = {o: arima.forecast(y[:o], arima.fit(y[:o], ORDER, 7, True), ahead) for o in starts}
    naive = {o: y[o - 7:o] for o in starts}
    mae = [float(np.mean([np.abs(t[o] - y[o:o + ahead]).mean() for o in starts])) for t in (plain, naive, ours)]
    assert mae[2] == min(mae)
    first = starts[3] - 7

    def follow(table, color, name):
        def draw(fig, p):
            ax = fig.add_axes(WIDE)
            ax.plot(np.arange(first, n), y[first:], color=ds.SUB, lw=2, marker="o", ms=5, label="実際")
            shown = starts[3:][:max(1, int(p * 5))]
            for i, o in enumerate(shown):
                ax.plot(np.arange(o, o + ahead), table[o], color=color, lw=4, marker="s", ms=6, label=name if i == 0 else None)
                ax.axvline(o - .5, color="#bbbbbb", lw=1, ls=":")
            ax.set(xlim=(first - 1, n), ylim=(y[first:].min() - 5, y[first:].max() + 5), xlabel="日")
            ax.set_title("1日の売上（万円）", loc="left", fontsize=16, color=ds.SUB)
            ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False, fontsize=15)
        return draw

    def bars(fig, p):
        ax = fig.add_axes([.2, .24, .6, .58])
        ax.bar(range(3), np.array(mae) * ease(p), color=[ds.BLUE, "#a8a8a8", ds.ORANGE], width=.55)
        for i, v in enumerate(mae):
            if p >= 1:
                ax.text(i, v + max(mae) * .02, f"{v:.1f}", ha="center", fontsize=17)
        ax.set(ylim=(0, max(mae) * 1.12))
        ax.set_xticks(range(3), ["ARIMA(1,1,1)", "先週の値を使う", "SARIMA"])
        ax.set_title("平均的なずれ（万円、8回の平均）", loc="left", fontsize=16, color=ds.SUB)
        ax.grid(axis="x", visible=False)

    m = Movie(path)
    m.scene("1. 周期を扱わない、簡単なARIMAでは", "週の始めに、それまでの記録だけで7日先まで予測します。\n直近の値だけを頼りにするため、土曜の山を予測できません。", follow(plain, ds.BLUE, "ARIMAの予測"), 4, 4)
    m.scene("2. SARIMAは、曜日の形も追う", "同じ日に立ち、同じ記録を使って予測しました。\n1週間前の値と外れを使うため、山と谷を再現できます。", follow(ours, ds.ORANGE, "SARIMAの予測"), 4, 4)
    m.scene("3. 単純な予測とも比べる", "周期のあるデータでは、「先週の値をそのまま使う」が手ごわい相手です。\nこれより良くなって初めて、SARIMAを使う意味があります。", bars, 2, 5, poster=True)
    return m.close()


if __name__ == "__main__":
    build({"seasonal": seasonal, "compare": compare}, Path(__file__).resolve().parents[1] / "assets")
