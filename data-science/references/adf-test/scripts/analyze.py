"""ADF検定: 時系列の水準が落ち着いている（定常）か、ふらふらと動き続ける（単位根がある）かを調べ、必要な差分の回数を示す。

例: python analyze.py sales.csv --column 売上 --time-col 日付 --where 店舗=渋谷店 --out results
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from stats_tools import Study, chance, find_period  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

# MacKinnon (1994, 2010) の近似式の係数。c=定数だけ、ct=定数と直線の傾向
SURFACE = {"c": {"edge": (-18.83, -1.61, 2.74), "small": (2.1659, 1.4412, .038269), "large": (1.7339, .93202, -.12745, -.010368),
                 "5%": (-2.86154, -2.8903, -4.234, -40.04)},
           "ct": {"edge": (-16.18, -2.89, .7), "small": (3.2512, 1.6047, .049588), "large": (2.5261, .61654, -.37956, -.060285),
                  "5%": (-3.41049, -4.3904, -9.036, -45.374)}}


def p_value(t: float, trend: str) -> float:
    low, middle, high = SURFACE[trend]["edge"]
    if t <= low or t >= high:
        return 0.0 if t <= low else 1.0
    terms = SURFACE[trend]["small" if t <= middle else "large"]
    return float(stats.norm.cdf(sum(c * t ** k for k, c in enumerate(terms))))


def regress(x: np.ndarray, lags: int, trend: str, skip: int) -> tuple[float, float]:
    """変化量を、1つ前の水準と過去の変化量で説明する回帰。(t値, AIC) を返す。"""
    d = np.diff(x)
    y = d[skip:]
    columns = [x[skip:-1], np.ones(len(y))]
    if trend == "ct":
        columns.append(np.arange(len(y)) / len(y))
    columns += [d[skip - k:-k] for k in range(1, lags + 1)]
    A = np.column_stack(columns)
    # 桁の違いで計算が不安定にならないよう、列の大きさをそろえてから解く
    size = np.sqrt((A ** 2).sum(0))
    size[size == 0] = 1
    A = A / size
    coef, _, rank, _ = np.linalg.lstsq(A, y, rcond=None)
    rest = y - A @ coef
    n, k = A.shape
    variance = rest @ rest / max(1, n - k)
    error = np.sqrt(variance * np.linalg.pinv(A.T @ A)[0, 0])
    aic = n * np.log(max(rest @ rest / n, 1e-300)) + 2 * k
    return float(coef[0] / error) if error > 0 else -np.inf, float(aic)


def adf(x: np.ndarray, trend="c") -> dict:
    """ADF検定。過去の変化量をいくつ入れるかは、AICで選ぶ。"""
    n = len(x)
    most = max(0, min(int(np.ceil(12 * (n / 100) ** .25)), n // 2 - 4))
    lags = min(range(most + 1), key=lambda k: regress(x, k, trend, most)[1])
    t, _ = regress(x, lags, trend, lags)
    used = n - lags - 1
    edge = sum(c / used ** k for k, c in enumerate(SURFACE[trend]["5%"]))
    return {"t": t, "p": p_value(t, trend), "lags": lags, "edge": edge}


def main() -> None:
    study = Study(__doc__, "ADF検定", series=True)
    x, label = study.line()
    n = len(x)
    plain, sloped = adf(x), adf(x, "ct")
    once = adf(np.diff(x)) if np.ptp(np.diff(x)) > 1e-12 * max(1, abs(x).max()) else {"p": 0.0, "t": -np.inf, "lags": 0, "edge": -2.86}
    twice = adf(np.diff(x, n=2)) if once["p"] >= .05 else None
    if plain["p"] < .05:
        kind, times = "stationary", 0
        verdict = "水準が落ち着いた（定常な）時系列とみなせます。差分は要りません。"
    elif sloped["p"] < .05:
        kind, times = "trend", 0
        verdict = "まっすぐな傾向のまわりで落ち着いている時系列です。傾向を取り除いてから使います（差を1回取る方法もあります）。"
    else:
        kind, times = "unit_root", 1 if once["p"] < .05 else 2 if twice and twice["p"] < .05 else None
        verdict = ("水準が動き続ける（定常とは言えない）時系列です。" + (f"差を{times}回取ると落ち着きます。" if times else "差を2回取っても落ち着きません。途中で状況が変わっていないかを確かめてください。"))
    rows = [["元の値（水準が一定）", plain], ["元の値（直線の傾向のまわり）", sloped], ["1つ前との差", once]] + ([["差の差", twice]] if twice else [])
    fig, axes = study.plt.subplots(2, 1, figsize=(9, 5.2))
    axes[0].plot(x, color=ds.BLUE, lw=1.4)
    axes[0].set_title(f"元の値（p値 {chance(plain['p'])}）", loc="left", fontsize=11)
    axes[1].plot(np.arange(1, n), np.diff(x), color=ds.ORANGE, lw=1.2)
    axes[1].axhline(0, color=ds.SUB, lw=.8)
    axes[1].set_title(f"1つ前との差（p値 {chance(once['p'])}）", loc="left", fontsize=11)
    ticks = np.linspace(0, n - 1, 6).astype(int)
    for ax in axes:
        ax.set_xticks(ticks, [label[i] for i in ticks])
    fig.tight_layout()
    study.report.figure(fig, "series.png", "元の値と、1つ前との差", "落ち着いた系列は、同じ高さのまわりを行き来します。動き続ける系列は、離れたまま戻りません。")
    study.report.heading("検定の結果", "検定統計量が5%の境目より小さければ（p値が0.05未満なら）、落ち着いているとみなします。")
    study.report.table(["調べた系列", "検定統計量", "5%の境目", "p値", "判定"],
                       [[name, f"{r['t']:.2f}", f"{r['edge']:.2f}", f"{chance(r['p'])}", "定常" if r["p"] < .05 else "定常とは言えない"] for name, r in rows])
    if n < 60:
        study.notes.append(f"{n}時点では、落ち着いた系列でも「定常とは言えない」と出やすくなります。")
    if kind == "unit_root":
        study.notes.append("p値が大きいのは「定常という証拠が足りない」という意味で、単位根がある証明ではありません。途中で水準が一度変わっただけの系列でも、こうなります。")
    m = find_period(x)
    if m:
        study.notes.append(f"{m}時点ごとの周期があります。この検定は周期を調べません。周期は stl や sarima で扱ってください。")
    study.finish(verdict, [f"{name}: 検定統計量 {r['t']:.2f}（5%の境目 {r['edge']:.2f}）、p値 {chance(r['p'])}" for name, r in rows],
                 kind=kind, differences=times, tests={name: r for name, r in rows}, period=m, count=n)


if __name__ == "__main__":
    main()
