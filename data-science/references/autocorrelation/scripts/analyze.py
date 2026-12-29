"""自己相関: 時系列が、何時点前の自分とどれだけ似ているかを調べ、周期と、過去の値が効く長さを見つける。

例: python analyze.py sales.csv --column 売上 --time-col 日付 --where 店舗=渋谷店 --out results
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from stats_tools import Study, acf, chance, find_period  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402


def pacf(r: np.ndarray) -> np.ndarray:
    """自己相関から、間の時点の影響を除いた偏自己相関を求める（レビンソン・ダービン法）。"""
    out, phi = np.ones(len(r)), np.array([])
    for k in range(1, len(r)):
        new = (r[k] - phi @ r[1:k][::-1]) / (1 - phi @ r[1:k])
        phi = np.append(phi - new * phi[::-1], new)
        out[k] = new
    return out


def main() -> None:
    study = Study(__doc__, "自己相関", lambda p: p.add_argument("--lags", type=int, help="何時点前まで調べるか"), series=True)
    x, _ = study.line()
    n, period = len(x), find_period(x)
    lags = study.args.lags or min(n // 3, max(24, 3 * (period or 8)), 120)
    if not 1 <= lags < n / 2:
        ds.fail(f"--lags は1以上、{n // 2}未満にしてください。")
    r = acf(x, lags)
    partial, edge = pacf(r), 1.96 / np.sqrt(n)
    test = min(lags, 2 * period if period else 10)
    q = n * (n + 2) * np.sum(r[1:test + 1] ** 2 / (n - np.arange(1, test + 1)))
    p = float(stats.chi2.sf(q, test))
    slow = lags >= 10 and (r[1:11] > .5).all() and r[1] > .85
    strong = [int(k) for k in np.argsort(-abs(partial[1:]))[:5] + 1 if abs(partial[k]) > 1.5 * edge]

    fig, axes = study.plt.subplots(2, 1, figsize=(9, 5.6), sharex=True)
    for ax, value, title in ((axes[0], r, "自己相関"), (axes[1], partial, "偏自己相関（間の時点の影響を除いたもの）")):
        ax.axhspan(-edge, edge, color=ds.PALE, alpha=.6, lw=0)
        ax.axhline(0, color=ds.SUB, lw=.8)
        k = np.arange(1, lags + 1)
        ax.bar(k, value[1:], width=.6, color=[ds.ORANGE if period and i % period == 0 else ds.BLUE for i in k])
        ax.set_title(title, loc="left", fontsize=11)
    axes[1].set_xlabel("何時点前か")
    fig.tight_layout()
    study.report.figure(fig, "acf.png", "過去の自分との似かた", "水色の帯は、つながりがなくても偶然で出る範囲です。オレンジは、見つかった周期の倍数の位置です。")
    if p >= .05:
        verdict = "過去の値とのつながりは見つかりませんでした。過去の値だけからの予測は難しい系列です。"
    else:
        verdict = "過去の値とつながりがあり、履歴から予測できる見込みがあります。" + (f"{period}時点ごとの周期があります。" if period else "はっきりした周期は見つかりません。")
    lines = [f"1時点前との自己相関 {r[1]:.2f}" + (f" / {period}時点前との自己相関 {r[period]:.2f}" if period and period <= lags else ""),
             f"つながりの検定（リュング・ボックス、{test}時点前まで）: p値 {chance(p)}"]
    if strong:
        lines.append(f"特に効いている過去: {'、'.join(map(str, sorted(strong)))}時点前（特徴量の候補）")
    if slow:
        study.notes.append("自己相関がなかなか減りません。水準がゆっくり動いている（傾向がある）系列です。adf-test で確かめ、差を取ってから見直してください。")
    if n < 50:
        study.notes.append(f"{n}時点と短いため、弱いつながりは見つけられません。")
    np.savetxt(study.out / "acf.csv", np.column_stack([np.arange(lags + 1), r, partial]), delimiter=",", header="lag,acf,pacf", comments="", fmt=["%d", "%.6f", "%.6f"])
    study.finish(verdict, lines, period=period, p_value=p, band=edge, strong_lags=sorted(strong), slow=bool(slow), acf=[round(float(v), 4) for v in r[:41]])


if __name__ == "__main__":
    main()
