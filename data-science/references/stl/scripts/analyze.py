"""STL分解: 時系列を、傾向・季節・残りの3つに分ける。季節を除いた値や、ふだんと違う時点の発見に使う。

例: python analyze.py sales.csv --column 売上 --time-col 日付 --where 店舗=渋谷店 --out results
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from stats_tools import Study, find_period, s  # noqa: E402

import numpy as np  # noqa: E402


def loess(y: np.ndarray, width: int, at: np.ndarray, weight=None) -> np.ndarray:
    """近くの点ほど重く見て直線を当てはめ、位置 at での値を求める。width は使う点の数。"""
    n, x = len(y), np.arange(len(y), dtype=float)
    k = min(width, n)
    left = np.clip(np.ceil(at - k / 2).astype(int), 0, n - k)
    index = left[:, None] + np.arange(k)
    gap = abs(x[index] - at[:, None])
    reach = gap.max(1) * (width / k if width > n else 1)
    w = np.clip(1 - (gap / np.maximum(reach, 1e-12)[:, None]) ** 3, 0, None) ** 3
    if weight is not None:
        w = w * weight[index]
    total = w.sum(1)
    empty = total < 1e-12
    w = np.where(empty[:, None], 1, w)
    w /= w.sum(1, keepdims=True)
    middle = (w * x[index]).sum(1)
    away = x[index] - middle[:, None]
    spread = (w * away ** 2).sum(1)
    slope = np.where(spread > 1e-9, (w * away * y[index]).sum(1) / np.maximum(spread, 1e-9), 0)
    return (w * y[index]).sum(1) + slope * (at - middle)


def odd(v: float) -> int:
    v = int(np.ceil(v))
    return v + 1 - v % 2


def stl(y: np.ndarray, m: int, season_width=11, robust=True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """STL分解（Cleveland ほか 1990）。(傾向, 季節, 残り) を返す。season_width が小さいほど、季節の形の変化に素早く合わせる。"""
    n, trend, weight = len(y), np.zeros(len(y)), None
    low, wide = odd(m), odd(1.5 * m / (1 - 1.5 / season_width))
    average = lambda v, k: np.convolve(v, np.ones(k) / k, "valid")  # noqa: E731
    for _ in range(6 if robust else 1):
        for _ in range(2):
            rest = y - trend
            cycle = np.empty(n + 2 * m)
            for k in range(m):  # 同じ曜日どうし、のように抜き出してならす。前後に1周期ずつ伸ばす
                part = rest[k::m]
                cycle[k::m] = loess(part, season_width, np.arange(-1, len(part) + 1, dtype=float), None if weight is None else weight[k::m])
            smooth = loess(average(average(average(cycle, m), m), 3), low, np.arange(n, dtype=float))
            season = cycle[m:m + n] - smooth
            trend = loess(y - season, wide, np.arange(n, dtype=float), weight)
        left = y - trend - season
        edge = 6 * np.median(abs(left))
        if edge <= 1e-12 * max(1, abs(y).max()):
            break
        weight = np.clip(1 - (left / edge) ** 2, 0, None) ** 2  # 大きく外れた時点の影響を弱める
    return trend, season, y - trend - season


def main() -> None:
    def options(p):
        p.add_argument("--period", type=int, help="1周期の時点数（日ごとの曜日の周期なら7）。省略すると自動で探す")
        p.add_argument("--window", type=int, default=11, help="季節の形をならす周期の数。大きいほど、毎周期同じ形とみなす")

    study = Study(__doc__, "STL分解", options, series=True)
    x, label = study.line()
    n, a = len(x), study.args
    m = a.period or find_period(x)
    if m is None:
        ds.fail("周期が見つかりません。1周期の時点数が分かっていれば --period で指定してください（日ごとの曜日の周期なら7）。")
    if m < 2 or n < 2 * m + 1:
        ds.fail(f"周期は2以上で、データは2周期より長い必要があります（周期{m}、{n}時点）。")
    if a.window < 3:
        ds.fail("--window は3以上にしてください。")
    trend, season, rest = stl(x, m, odd(a.window))
    strength = lambda part: float(max(0, 1 - rest.var() / max((part + rest).var(), 1e-300)))  # noqa: E731
    st, ss = strength(trend), strength(season)
    spread = 1.4826 * np.median(abs(rest - np.median(rest)))
    odd_ones = [int(i) for i in np.argsort(-abs(rest)) if abs(rest[i] - np.median(rest)) > 4 * spread]

    fig, axes = study.plt.subplots(4, 1, figsize=(9, 8), sharex=True)
    for ax, value, name, color in zip(axes, (x, trend, season, rest), ("元の値", "傾向", "季節", "残り"), (ds.INK, ds.BLUE, ds.ORANGE, "#8a8a8a")):
        ax.plot(value, color=color, lw=1.3)
        ax.set_title(name, loc="left", fontsize=11)
    if odd_ones:
        axes[3].scatter(odd_ones, rest[odd_ones], color=ds.ORANGE, s=26, zorder=3)
    ticks = np.linspace(0, n - 1, 6).astype(int)
    axes[3].set_xticks(ticks, [label[i] for i in ticks])
    fig.tight_layout()
    study.report.figure(fig, "stl.png", "3つに分けた結果", "元の値 = 傾向 + 季節 + 残り。残りの丸は、ふだんのぶれを大きく超えた時点です。縦軸の幅は図ごとに違います。")
    last = np.array([season[-m:][(k - n) % m] for k in range(m)])
    fig, ax = study.plt.subplots(figsize=(8, 3.2))
    ax.bar(range(1, m + 1), last, color=ds.ORANGE, width=.7)
    ax.axhline(0, color=ds.SUB, lw=.8)
    ax.set(xlabel=f"周期の中の位置（1番目＝データの最初の時点 {label[0]} と同じ位置）", ylabel="季節の分")
    study.report.figure(fig, "season.png", "直近の1周期の形", "0より上なら、その位置では傾向より高くなります。")
    import pandas as pd
    pd.DataFrame({"時点": label, "元の値": x, "傾向": trend, "季節": season, "残り": rest, "季節を除いた値": x - season}).to_csv(study.out / "stl.csv", index=False, encoding="utf-8-sig")
    change = trend[-1] - trend[0]
    word = lambda v: "強い" if v >= .6 else "ある" if v >= .3 else "弱い"  # noqa: E731
    lines = [f"季節の強さ {ss:.2f} / 傾向の強さ {st:.2f}（0〜1、1に近いほどはっきりしている）",
             f"傾向は最初から最後までに {'+' if change >= 0 else '−'}{s(abs(change))}（{s(trend[0])} → {s(trend[-1])}）",
             f"季節による上下の幅は {s(np.ptp(last))}"]
    if odd_ones:
        lines.append("ふだんと違う時点: " + "、".join(f"{label[i]}（残り {'+' if rest[i] > 0 else '−'}{s(abs(rest[i]))}）" for i in odd_ones[:5]) + (f" など{len(odd_ones)}時点" if len(odd_ones) > 5 else ""))
    if (x > 0).all() and n >= 4 * m:
        blocks = n // m
        size = np.array([np.ptp((x - trend)[i * m:(i + 1) * m]) for i in range(blocks)])
        level = np.array([trend[i * m:(i + 1) * m].mean() for i in range(blocks)])
        if np.ptp(level) > .3 * level.mean() and np.corrcoef(size, level)[0, 1] > .7:
            study.notes.append("水準が高いほど、季節の幅も広がっています。値の対数を取った列を作ってから分解すると、きれいに分かれます。")
    if n < 5 * m:
        study.notes.append(f"データが{n / m:.1f}周期分しかなく、季節の形は1回ごとの事情に左右されます。")
    study.settings["周期"] = f"{m}時点"
    study.finish(f"{m}時点ごとの季節は{word(ss)}、傾向は{word(st)}時系列です。季節を除いた値を stl.csv に保存しました。", lines,
                 period=m, seasonal_strength=ss, trend_strength=st, unusual=[label[i] for i in odd_ones], season=[float(v) for v in last])


if __name__ == "__main__":
    main()
