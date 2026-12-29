"""不偏分散: 一部のデータから、全体（母集団）のばらつきを偏りなく推定する（÷(n−1)）。

例: python analyze.py sample.csv --column 重さ --out results
    python analyze.py sample.csv --column 重さ --by 機械 --out results
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from stats_tools import Study, chance, s  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402


def limits(x: np.ndarray, rng, rounds=2000) -> tuple[list, list]:
    """分散の95%の幅を、正規分布を仮定した式と、抜き出し直しの2通りで求める。"""
    n, v = len(x), x.var(ddof=1)
    formula = [(n - 1) * v / stats.chi2.ppf(.975, n - 1), (n - 1) * v / stats.chi2.ppf(.025, n - 1)]
    draws = x[rng.integers(0, n, (rounds, n))].var(axis=1, ddof=1)
    return formula, list(np.percentile(draws, [2.5, 97.5]))


def main() -> None:
    study = Study(__doc__, "不偏分散", lambda p: p.add_argument("--by", help="ばらつきに差があるかを比べる列"))
    x = study.values(least=5)
    n, v, plain = len(x), x.var(ddof=1), x.var()
    formula, boot = limits(x, study.rng)
    tail = float(stats.kurtosis(x))
    normal = abs(tail) < 1 and abs(stats.skew(x)) < 1
    low, high = formula if normal else boot
    lines = [f"標準偏差 {s(v ** .5)}（95%の幅 {s(low ** .5)} 〜 {s(high ** .5)}）/ {n:,}件",
             f"÷n の標本分散は {s(plain)}（{1 - plain / v:.1%}小さい）"]
    result = {"variance": v, "sd": v ** .5, "low": low, "high": high, "sample_variance": plain, "count": n}
    if not normal:
        study.notes.append("値の分布が正規分布から外れているため、幅は抜き出し直し（ブートストラップ）で求めました。極端な値が多いと、実際の幅はさらに広いことがあります。")
    fig, ax = study.plt.subplots(figsize=(8, 3.4))
    size = np.unique(np.geomspace(5, max(6, n), 40).astype(int))
    mixed = study.rng.permutation(x)
    ax.plot(size, [mixed[:k].var(ddof=1) for k in size], color=ds.BLUE, lw=2.5, label="不偏分散（÷(n−1)）")
    ax.plot(size, [mixed[:k].var() for k in size], color=ds.ORANGE, lw=2, ls="--", label="標本分散（÷n）")
    ax.set(xlabel="使った件数", ylabel="分散", xscale="log")
    ax.legend(frameon=False)
    study.report.figure(fig, "size.png", "件数と推定の落ち着き方", "無作為に並べ、先頭から件数を増やしていった結果です。右端で横ばいなら、推定は落ち着いています。")
    verdict = f"全体の分散は {s(v)} と推定されます（95%の幅 {s(low)} 〜 {s(high)}）。"
    if study.args.by:
        found = study.groups(study.args.by)
        rows = {k: (len(g), g.var(ddof=1), *limits(g, study.rng)[0 if normal else 1]) for k, g in found.items()}
        rows = dict(sorted(rows.items(), key=lambda item: item[1][1]))
        fig, ax = study.plt.subplots(figsize=(8, 1.2 + .45 * len(rows)))
        for i, (_, m, a, b) in enumerate(rows.values()):
            ax.plot([a ** .5, b ** .5], [i, i], color=ds.BLUE, lw=2)
            ax.scatter([m ** .5], [i], color=ds.BLUE, s=45, zorder=3)
        ax.set_yticks(range(len(rows)), list(rows))
        ax.set(xlabel=f"{study.name}の標準偏差", ylim=(-.6, len(rows) - .4))
        study.report.figure(fig, "groups.png", f"{study.args.by}ごとの標準偏差と95%の幅", "点が推定値、線が95%の幅です。")
        lines += [f"{k}: 分散 {s(m)}（{s(a)} 〜 {s(b)}、{c}件）" for k, (c, m, a, b) in reversed(rows.items())]
        result["groups"] = {k: {"count": r[0], "variance": r[1], "low": r[2], "high": r[3]} for k, r in rows.items()}
        if len(found) > 1:
            p = float(stats.levene(*found.values()).pvalue)
            result["groups_p_value"] = p
            verdict += f"グループのばらつきに差が{'あると言えます' if p < .05 else 'あるとは言えません'}（p値 {chance(p)}）。"
    study.notes = list(dict.fromkeys(study.notes))
    study.finish(verdict, lines, **result)


if __name__ == "__main__":
    main()
