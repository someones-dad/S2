"""標本平均: 一部のデータから全体（母集団）の平均を推定し、95%の幅を付ける。

例: python analyze.py survey.csv --column 満足度 --out results
    python analyze.py survey.csv --column 満足度 --by 店舗 --out results
    python analyze.py survey.csv --column 重さ --against 500 --out results
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from stats_tools import Study, chance, s  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402


def interval(x: np.ndarray, total=None) -> tuple[float, float, float]:
    """標本平均、標準誤差、95%の幅（片側）。total は全体の件数。"""
    n = len(x)
    error = x.std(ddof=1) / np.sqrt(n) * (np.sqrt(max(0, (total - n) / (total - 1))) if total else 1)
    return float(x.mean()), float(error), float(stats.t.ppf(.975, n - 1) * error)


def main() -> None:
    def options(p):
        p.add_argument("--by", help="グループごとに平均を求める列")
        p.add_argument("--against", type=float, help="比べたい基準の値。平均が違うと言えるかを調べる")
        p.add_argument("--total", type=int, help="全体（母集団）の件数。分かれば幅が正確になる")

    study = Study(__doc__, "標本平均", options)
    x, a = study.values(least=5), study.args
    n = len(x)
    if a.total and a.total < n:
        ds.fail("--total は、データの件数以上にしてください。")
    mean, error, half = interval(x, a.total)
    boot = np.array([study.rng.choice(x, n).mean() for _ in range(2000)])
    low, high = np.percentile(boot, [2.5, 97.5])
    lines = [f"標準誤差 {s(error)} / 標準偏差 {s(x.std(ddof=1))} / {n:,}件",
             f"幅を半分にするには、約{4 * n:,}件が必要"]
    if n < 30 or abs(stats.skew(x)) > 2:
        study.notes.append(f"件数が少ないか、値の偏りが大きいため、抜き出し直しで求めた幅（{s(low)} 〜 {s(high)}）も確かめてください。")
    result = {"mean": mean, "standard_error": error, "low": mean - half, "high": mean + half, "bootstrap": [low, high], "count": n}
    verdict = f"全体の平均は {s(mean)} と推定されます（95%の幅 {s(mean - half)} 〜 {s(mean + half)}）。"
    if a.against is not None:
        t = (mean - a.against) / error if error else np.inf
        p = float(2 * stats.t.sf(abs(t), n - 1))
        verdict += (f"基準の{s(a.against)}とは差があると言えます" if p < .05 else f"基準の{s(a.against)}と差があるとは言えません") + f"（p値 {chance(p)}）。"
        result["p_value"] = p
    fig, ax = study.plt.subplots(figsize=(8, 3.6))
    ax.hist(boot, bins=40, color=ds.PALE, edgecolor="white")
    ax.axvline(mean, color=ds.BLUE, lw=2.5, label="標本平均")
    ax.axvspan(mean - half, mean + half, color=ds.BLUE, alpha=.1, label="95%の幅")
    if a.against is not None:
        ax.axvline(a.against, color=ds.ORANGE, lw=2, ls="--", label="基準")
    ax.set(xlabel=f"{study.name}の平均", ylabel="回数（2000回中）")
    ax.legend(frameon=False)
    study.report.figure(fig, "mean.png", "平均のぶれ", "手元のデータから同じ件数を抜き出し直すことを、2000回繰り返した平均の分布です。")
    if a.by:
        found = {k: interval(v) + (len(v),) for k, v in study.groups(a.by).items()}
        found = dict(sorted(found.items(), key=lambda item: item[1][0]))
        fig, ax = study.plt.subplots(figsize=(8, 1.2 + .45 * len(found)))
        ax.errorbar([v[0] for v in found.values()], range(len(found)), xerr=[v[2] for v in found.values()], fmt="o", color=ds.BLUE, capsize=4, lw=2)
        ax.set_yticks(range(len(found)), list(found))
        ax.set(xlabel=f"{study.name}の平均", ylim=(-.6, len(found) - .4))
        study.report.figure(fig, "groups.png", f"{a.by}ごとの平均と95%の幅", "幅が重ならなければ、差がある見込みが高いと言えます。重なっていても、差がないとは限りません。")
        lines += [f"{k}: {s(m)}（{s(m - h)} 〜 {s(m + h)}、{c}件）" for k, (m, _, h, c) in reversed(found.items())]
        result["groups"] = {k: {"mean": v[0], "low": v[0] - v[2], "high": v[0] + v[2], "count": v[3]} for k, v in found.items()}
        if len(found) > 1:
            p = float(stats.f_oneway(*study.groups(a.by).values(), equal_var=False).pvalue)
            result["groups_p_value"] = p
            lines.append(f"グループの平均に差が{'あると言えます' if p < .05 else 'あるとは言えません'}（p値 {chance(p)}）")
    study.notes = list(dict.fromkeys(study.notes))
    study.notes.append("この幅は、データが無作為に選ばれている場合のものです。答えてくれた人だけの調査のような偏りは、件数を増やしても消えません。")
    study.finish(verdict, lines, **result)


if __name__ == "__main__":
    main()
