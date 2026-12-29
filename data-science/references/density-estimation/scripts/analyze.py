"""確率密度推定: ヒストグラム・分布の型・カーネル密度推定を比べ、値の出やすさを最もよく表す方法を選ぶ。

例: python analyze.py data.csv --column 購入額 --out results
    python analyze.py data.csv --column 購入額 --between 1000,3000 --out results
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from stats_tools import Study, floats, s  # noqa: E402

import numpy as np  # noqa: E402
from distributions import FAMILIES, choose_width, kernel_log, usable  # noqa: E402


def histogram_log(at, x):
    """ヒストグラムを密度とみなした対数。空の箱で0にならないよう、わずかに底上げする。"""
    edges = np.histogram_bin_edges(x, "fd")
    if len(edges) > 201:
        edges = np.linspace(x.min(), x.max(), 201)
    count, _ = np.histogram(x, edges)
    share = (count + .5) / (count.sum() + .5 * len(count) + .5)
    k = np.searchsorted(edges, at, "right") - 1
    inside = (at >= edges[0]) & (at <= edges[-1])
    k = np.clip(k, 0, len(count) - 1)
    # 範囲の外にも、わずかな確率を残す
    return np.where(inside, np.log(share[k] / np.diff(edges)[k]), np.log(.5 / (count.sum() + .5 * len(count) + .5) / np.ptp(edges)))


def main() -> None:
    study = Study(__doc__, "確率密度推定", lambda p: p.add_argument("--between", type=floats, help="確率を求める範囲（例: 1000,3000）"))
    x, rng = study.values(least=30), study.rng
    if study.args.between and (len(study.args.between) != 2 or study.args.between[0] >= study.args.between[1]):
        ds.fail("--between は「下限,上限」の順に2つ指定してください。")
    found = usable(x)
    if found in (["bernoulli"], ["poisson"]):
        ds.fail(f"「{study.name}」は{'0と1だけ' if found == ['bernoulli'] else '件数のような、とびとび'}の値で、密度では表せません。maximum-likelihood で{FAMILIES[found[0]].name}を当てはめてください。")
    lower = 0.0 if x.min() >= 0 and x.min() < .1 * x.std() else None
    ways = {"ヒストグラム": lambda train: lambda at: histogram_log(at, train),
            "カーネル密度推定": lambda train: (lambda h: lambda at: kernel_log(at, train, h, lower))(choose_width(train, rng, lower)[0])}
    for key in found:
        ways[FAMILIES[key].name] = lambda train, f=FAMILIES[key]: (lambda theta: lambda at: f.log(at, theta))(f.estimate(train))
    use = rng.permutation(x)[:5000]
    fold = np.arange(len(use)) % 5
    score = {name: np.concatenate([way(use[fold != k])(use[fold == k]) for k in range(5)]).clip(-700) for name, way in ways.items()}
    order = sorted(score, key=lambda name: -score[name].mean())
    best, parametric = order[0], next(name for name in order if name not in ("ヒストグラム", "カーネル密度推定"))
    # 差が誤差の範囲なら、式で書ける分布を選ぶ
    gap = score[best] - score[parametric]
    close = best != parametric and gap.mean() < 2 * gap.std() / np.sqrt(len(gap))
    choice = parametric if close else best

    density = ways[choice](x)
    pad = .1 * np.ptp(x)
    grid = np.linspace(x.min() if lower is not None or x.min() > 0 and x.min() < pad else x.min() - pad, x.max() + pad, 600)
    fig, ax = study.plt.subplots(figsize=(8.5, 4))
    ax.hist(x, bins="fd" if len(np.histogram_bin_edges(x, "fd")) < 100 else 80, density=True, color="#e6e6e6", edgecolor="white")
    ax.plot(grid, np.exp(density(grid)), color=ds.BLUE, lw=2.8, label=choice)
    other = next(name for name in order if name != choice and name != "ヒストグラム")
    ax.plot(grid, np.exp(ways[other](x)(grid)), color=ds.ORANGE, lw=1.8, ls="--", label=other)
    ax.set(xlabel=study.name, ylabel="確率密度")
    ax.legend(frameon=False)
    study.report.figure(fig, "density.png", "推定した確率密度", "灰色はヒストグラムです。青が選んだ方法、オレンジが次の候補です。")
    study.report.heading("当てはまりの比較", "データを5つに分け、使わなかった分の値をどれだけ言い当てたかです。1件あたりの対数尤度で、大きいほど良い値です。")
    study.report.table(["方法", "1件あたりの対数尤度"], [[name + ("（選択）" if name == choice else ""), f"{score[name].mean():.4f}"] for name in order])
    np.savetxt(study.out / "density.csv", np.column_stack([grid, np.exp(density(grid))]), delimiter=",", header="value,density", comments="", fmt="%.8g")
    result = {"choice": choice, "scores": {k: v.mean() for k, v in score.items()}, "count": len(x)}
    lines = ["当てはまり（大きいほど良い）: " + "、".join(f"{name} {score[name].mean():.3f}" for name in order[:4])]
    family = next((f for f in FAMILIES.values() if f.name == choice), None)
    if family:
        theta = family.estimate(x)
        lines.append("推定した値: " + "、".join(f"{k} {s(v)}" for k, v in zip(family.params, theta)))
        result["parameters"] = dict(zip(family.params, theta))
    if study.args.between:
        a, b = study.args.between
        fine = np.linspace(a, b, 4001)
        chance = float(np.trapezoid(np.exp(density(fine)), fine)) if hasattr(np, "trapezoid") else float(np.trapz(np.exp(density(fine)), fine))
        lines.append(f"{s(a)} 〜 {s(b)} に入る確率: {chance:.1%}（実際のデータでは {np.mean((x >= a) & (x <= b)):.1%}）")
        result["probability"] = chance
    if len(np.unique(x)) < .2 * len(x):
        study.notes.append("同じ値が何度も現れています。丸めた値か、とびとびの値なら、密度は目安として見てください。")
    study.notes.append("データの範囲の外側（まだ起きていない大きな値など）の確率は、選んだ方法の仮定に強く左右されます。")
    reason = "差は誤差の範囲なので、式で書けるほうを選びました" if close else "使わなかったデータへの当てはまりが最も良い方法です"
    study.finish(f"「{study.name}」の分布は、{choice}で表すのがよさそうです（{reason}）。", lines, **result)


if __name__ == "__main__":
    main()
