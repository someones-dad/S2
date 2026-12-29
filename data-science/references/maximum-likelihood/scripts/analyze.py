"""最尤法: 分布の型ごとに、データに最も合う値（平均や広がり）を求め、どの型が合うかを比べる。

例: python analyze.py data.csv --column 待ち時間 --out results
    python analyze.py data.csv --column 寿命 --dist weibull --above 1000 --out results
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from stats_tools import Study, s  # noqa: E402

import numpy as np  # noqa: E402
from distributions import FAMILIES, usable  # noqa: E402
from scipy import stats  # noqa: E402


def distance(x, frozen) -> float:
    """データと分布の、累積の割合の最大のずれ（コルモゴロフ・スミルノフ）。"""
    return float(stats.kstest(x, frozen.cdf).statistic)


def main() -> None:
    def options(p):
        p.add_argument("--dist", choices=list(FAMILIES), help="分布の型。省略すると、合う型を自動で選ぶ")
        p.add_argument("--above", type=float, help="この値を超える確率も求める")

    study = Study(__doc__, "最尤法", options)
    x, rng = study.values(least=10), study.rng
    if len(x) > 20000:
        x = rng.choice(x, 20000, replace=False)
        study.notes.append("無作為に選んだ20,000件で計算しました。")
    keys = [study.args.dist] if study.args.dist else usable(x)
    if not all(FAMILIES[k].fits(x) for k in keys):
        ds.fail(f"「{study.name}」の値は、{FAMILIES[keys[0]].name}（{FAMILIES[keys[0]].use}）に当てはまりません。")
    fits = {}
    for k in keys:
        theta = FAMILIES[k].estimate(x)
        log = float(FAMILIES[k].log(x, theta).sum())
        fits[k] = {"theta": theta, "log": log, "aic": 2 * len(theta) - 2 * log}
    order = sorted(fits, key=lambda k: fits[k]["aic"])
    best = order[0]
    family, theta = FAMILIES[best], fits[best]["theta"]
    frozen, n = family.freeze(theta), len(x)

    # 推定した分布から同じ件数のデータを作り直し、推定値のぶれと、当てはまりの良し悪しの目安を得る
    count = {"t": 60}.get(best, 200)
    size = min(n, 2000)
    remade = [frozen.rvs(size=size, random_state=rng).astype(float) for _ in range(count)]
    again = [family.estimate(r) for r in remade if np.ptp(r) > 0 or family.values != "any"]
    low, high = np.percentile(again, [2.5, 97.5], axis=0)
    shrink = np.sqrt(size / n)
    low, high = np.array(theta) - (theta - low) * shrink, np.array(theta) + (high - theta) * shrink
    discrete, p = family.values in ("count", "binary"), None
    if best == "poisson":
        spread = x.var(ddof=1) / x.mean()
        p = float(np.mean([abs(np.log(max(r.var(ddof=1), 1e-9) / max(r.mean(), 1e-9))) >= abs(np.log(max(spread, 1e-9))) for r in remade]))
    elif not discrete:
        part = x if n <= size else rng.choice(x, size, replace=False)
        own = distance(part, family.freeze(family.estimate(part)))
        p = float(np.mean([distance(r, family.freeze(t)) >= own for r, t in zip(remade, again)]))
    result = {"dist": best, "parameters": {k: {"value": v, "low": a, "high": b} for k, v, a, b in zip(family.params, theta, low, high)},
              "aic": {k: f["aic"] for k, f in fits.items()}, "fit_p_value": p, "count": n}

    fig, axes = study.plt.subplots(1, 1 if discrete else 2, figsize=(6 if discrete else 10, 3.9), squeeze=False)
    ax = axes[0][0]
    if discrete:
        at = np.arange(0, int(x.max()) + 2)
        ax.bar(at - .2, [np.mean(x == k) for k in at], .4, color=ds.PALE, label="データ")
        ax.bar(at + .2, frozen.pmf(at), .4, color=ds.BLUE, label=family.name)
        ax.set_ylabel("割合")
    else:
        a, b = np.percentile(x, [0, 99.5])
        grid = np.linspace(a, b, 400)
        ax.hist(x[x <= b], bins=min(60, max(10, int(n ** .5))), density=True, color="#e6e6e6", edgecolor="white")
        for k, color, style in zip(order[:2], (ds.BLUE, ds.ORANGE), ("-", "--")):
            ax.plot(grid, FAMILIES[k].freeze(fits[k]["theta"]).pdf(grid), color=color, ls=style, lw=2.4, label=FAMILIES[k].name)
        ax.set_ylabel("確率密度")
        q = (np.arange(1, n + 1) - .5) / n
        expected = frozen.ppf(q)
        axes[0][1].plot(expected, expected, color=ds.ORANGE, lw=1.5)
        axes[0][1].scatter(expected, np.sort(x), s=10, color=ds.BLUE, alpha=.6, lw=0)
        axes[0][1].set(xlabel=f"{family.name}ならこの値", ylabel="実際の値", title="当てはまりの確認")
    ax.set_xlabel(study.name)
    ax.legend(frameon=False)
    fig.tight_layout()
    study.report.figure(fig, "fit.png", "当てはめた分布", "右の図がある場合、点が線に沿っていれば、よく合っています。両端の外れは、極端な値の見積もりが外れることを意味します。")
    study.report.heading("型の比較", "AICは、当てはまりの良さから、推定した値の数だけ差し引いた指標です。小さいほど良く、差が2未満なら優劣はつきません。")
    study.report.table(["分布の型", "推定した値", "対数尤度", "AIC"],
                       [[FAMILIES[k].name, "、".join(f"{a} {s(b)}" for a, b in zip(FAMILIES[k].params, fits[k]["theta"])), f"{fits[k]['log']:.1f}", f"{fits[k]['aic']:.1f}"] for k in order])
    lines = [f"{k} {s(v)}（95%の幅 {s(a)} 〜 {s(b)}）" for k, v, a, b in zip(family.params, theta, low, high)]
    if len(order) > 1:
        lines.append("AIC（小さいほど良い）: " + "、".join(f"{FAMILIES[k].name} {fits[k]['aic']:.1f}" for k in order[:4]))
        if fits[order[1]]["aic"] - fits[best]["aic"] < 2:
            study.notes.append(f"{FAMILIES[order[1]].name}との差は小さく、どちらとも決められません。")
    if study.args.above is not None:
        chance = float(frozen.sf(study.args.above))
        lines.append(f"{s(study.args.above)}を超える確率: {chance:.2%}（実際のデータでは {np.mean(x > study.args.above):.2%}）")
        result["above"] = chance
    verdict = f"「{study.name}」に最も合うのは{family.name}です。" if len(keys) > 1 else f"{family.name}を当てはめました。"
    if p is not None and p < .05:
        verdict += "ただし、データとのずれが大きく、この型では表しきれていません。"
        study.notes.append("ばらつきが平均より大きい（または小さい）ため、ポアソン分布の仮定と合いません。" if best == "poisson"
                           else "型にこだわらず形を見るなら kernel-density を使ってください。件数が多いと、実用上は小さなずれでもここに出ます。")
    elif p is not None:
        verdict += "データとのずれは、偶然の範囲です。"
    study.finish(verdict, lines, **result)


if __name__ == "__main__":
    main()
