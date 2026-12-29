"""標本分散: 手元のデータそのもののばらつきを、偏差の2乗の平均（÷n）で表す。

例: python analyze.py data.csv --column 所要時間 --out results
    python analyze.py data.csv --column 所要時間 --by 担当 --out results
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from stats_tools import Study, s  # noqa: E402

import numpy as np  # noqa: E402


def main() -> None:
    study = Study(__doc__, "標本分散", lambda p: p.add_argument("--by", help="グループごとに比べる列"))
    x = study.values(least=2)
    n, mean, variance = len(x), x.mean(), x.var()
    sd = variance ** .5
    share = np.sort((x - mean) ** 2)[::-1]
    top = max(1, round(.05 * n))
    heavy = share[:top].sum() / share.sum()
    lines = [f"標準偏差 {s(sd)}（元と同じ単位）/ 平均 {s(mean)} / {n:,}件", f"平均から最も遠い{top}件が、ばらつきの{heavy:.0%}を占める"]
    ratio = sd / mean if (x >= 0).all() else None
    if ratio is not None:
        lines.append(f"変動係数（標準偏差÷平均） {ratio:.2f}。単位や大きさの違う列どうしは、この値で比べる")
    result = {"variance": variance, "sd": sd, "mean": mean, "cv": ratio, "count": n, "top5_share": heavy}
    fig, ax = study.plt.subplots(figsize=(8, 3.6))
    ax.hist(x, bins=min(50, max(10, int(n ** .5))), color=ds.PALE, edgecolor="white")
    ax.axvline(mean, color=ds.BLUE, lw=2.5, label="平均")
    ax.axvspan(mean - sd, mean + sd, color=ds.BLUE, alpha=.1, label="平均±標準偏差")
    ax.set(xlabel=study.name, ylabel="件数")
    ax.legend(frameon=False)
    study.report.figure(fig, "spread.png", "ばらつきの大きさ", f"平均±標準偏差の範囲に、{np.mean(abs(x - mean) <= sd):.0%}の値が入っています。")
    if study.args.by:
        found = dict(sorted(study.groups(study.args.by, 2).items(), key=lambda item: item[1].var()))
        fig, ax = study.plt.subplots(figsize=(8, 1.2 + .45 * len(found)))
        ax.boxplot(list(found.values()), orientation="horizontal", tick_labels=list(found), medianprops={"color": ds.BLUE, "lw": 2}, flierprops={"ms": 3})
        ax.set(xlabel=study.name)
        study.report.figure(fig, "groups.png", f"{study.args.by}ごとのばらつき", "下から、ばらつきの小さい順です。箱に、真ん中の半分の値が入っています。")
        study.report.table([study.args.by, "件数", "平均", "標本分散", "標準偏差"], [[k, len(v), s(v.mean()), s(v.var()), s(v.std())] for k, v in reversed(found.items())])
        lines += [f"{k}: 標本分散 {s(v.var())}、標準偏差 {s(v.std())}（{len(v)}件）" for k, v in reversed(found.items())]
        result["groups"] = {k: {"variance": v.var(), "sd": v.std(), "count": len(v)} for k, v in found.items()}
    if heavy > .5:
        study.notes.append("ばらつきの半分以上を、ごく一部の値が占めています。入力ミスや特別な事情がないかを確かめてください。")
    if n < 30:
        study.notes.append(f"全体のばらつきを推定したいなら、÷n では小さめに出ます。unbiased-variance（{s(x.var(ddof=1))}）を使ってください。")
    study.finish(f"「{study.name}」の標本分散は {s(variance)}、標準偏差は {s(sd)} です。", lines, **result)


if __name__ == "__main__":
    main()
