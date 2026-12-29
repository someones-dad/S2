"""尤度: 「平均は10か、12か」のような仮説ごとに、手元のデータがどれだけ起きやすいかを比べる。

例: python analyze.py data.csv --column 重さ --dist normal --values 500,505 --out results
    python analyze.py visits.csv --column 購入 --dist bernoulli --values 0.05,0.08 --out results
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from stats_tools import Study, floats, s  # noqa: E402

import numpy as np  # noqa: E402
from distributions import FAMILIES, usable  # noqa: E402

CHOICES = ["normal", "exponential", "poisson", "bernoulli"]


def log_likelihood(x, key: str, mean: float) -> float:
    """平均（割合）を mean と仮定したときの対数尤度。正規分布の標準偏差は、その平均のもとで最も合う値にする。"""
    theta = (mean, float(np.sqrt(((x - mean) ** 2).mean()))) if key == "normal" else (mean,)
    return float(FAMILIES[key].log(x, theta).sum())


def main() -> None:
    def options(p):
        p.add_argument("--dist", choices=CHOICES, help="仮定する分布。省略すると値の種類から決める")
        p.add_argument("--values", type=floats, required=True, help="比べる仮説。平均（0と1のデータなら割合）をカンマ区切りで並べる")

    study = Study(__doc__, "尤度", options)
    x = study.values()
    found = usable(x)[0]
    key = study.args.dist or (found if found in CHOICES else "normal")
    family, guesses = FAMILIES[key], study.args.values
    if not family.fits(x):
        ds.fail(f"「{study.name}」の値は、{family.name}（{family.use}）に当てはまりません。")
    if key != "normal" and min(guesses) <= 0 or key == "bernoulli" and max(guesses) >= 1:
        ds.fail("--values が、この分布で取れる範囲の外にあります。")
    mean, word = float(x.mean()), "割合" if key == "bernoulli" else "平均"
    top = log_likelihood(x, key, mean)
    logs = {g: log_likelihood(x, key, g) for g in guesses}
    order = sorted(guesses, key=lambda g: -logs[g])

    # 最大から1.92下がるまでの範囲が、95%の幅にあたる
    from scipy.optimize import brentq
    drop = lambda g: log_likelihood(x, key, g) - top + 1.92  # noqa: E731
    step = x.std() / np.sqrt(len(x))
    ends = []
    for sign, bound in ((-1, -np.inf if key == "normal" else 1e-12), (1, 1 - 1e-12 if key == "bernoulli" else np.inf)):
        far = mean
        for _ in range(60):
            far = np.clip(far + sign * step, bound, None) if sign < 0 else min(far + sign * step, bound)
            if drop(far) < 0:
                break
            step *= 1.5
        ends.append(brentq(drop, *sorted((mean, far))) if drop(far) < 0 else far)
    low, high = ends
    grid = np.linspace(min(low - (high - low) * .6, *guesses), max(high + (high - low) * .6, *guesses), 300)
    if key != "normal":
        grid = grid[(grid > 0) & (grid < 1 if key == "bernoulli" else True)]
    fig, ax = study.plt.subplots(figsize=(8.5, 4))
    ax.plot(grid, np.exp([log_likelihood(x, key, g) - top for g in grid]), color=ds.BLUE, lw=2.8)
    ax.axvspan(low, high, color=ds.BLUE, alpha=.1, label="95%の幅")
    for g in guesses:
        ax.plot([g, g], [0, np.exp(logs[g] - top)], color=ds.ORANGE, lw=1.5)
        ax.scatter([g], [np.exp(logs[g] - top)], color=ds.ORANGE, s=60, zorder=4)
    ax.scatter([], [], color=ds.ORANGE, label="比べる仮説")
    ax.set(xlabel=f"仮定した{word}", ylabel="尤度（最大を1とした比）", ylim=(0, 1.08))
    ax.legend(frameon=False)
    study.report.figure(fig, "likelihood.png", "仮説ごとの尤度", f"山の頂上が、データに最も合う{word}（{s(mean)}）です。確率の分布ではないので、面積には意味がありません。")
    study.report.heading("仮説の比較")
    study.report.table([f"仮定した{word}", "対数尤度", "最も合う仮説との尤度の比", "95%の幅"],
                       [[s(g), f"{logs[g]:.2f}", f"1 / {s(np.exp(min(700, logs[order[0]] - logs[g])))}", "内側" if low <= g <= high else "外側"] for g in order])
    lines = [f"{word}={s(g)}: 対数尤度 {logs[g]:.2f}（95%の幅の{'内側' if low <= g <= high else '外側'}）" for g in order]
    lines.append(f"データに最も合う{word}は {s(mean)}、95%の幅は {s(low)} 〜 {s(high)}")
    if len(order) > 1:
        gap = logs[order[0]] - logs[order[1]]
        strength = "ほとんど差がありません" if gap < np.log(3) else "いくらか支持されます" if gap < np.log(10) else "強く支持されます"
        ratio = "100万倍以上" if gap > np.log(1e6) else f"{s(np.exp(gap))}倍"
        verdict = f"{word}={s(order[0])} のほうがデータに合い、次の {s(order[1])} の{ratio}の尤度です。" + (strength if gap < np.log(3) else f"{s(order[0])}が{strength}") + "。"
    else:
        verdict = f"{word}={s(order[0])} は、95%の幅の{'内側にあり、データと矛盾しません' if low <= order[0] <= high else '外側にあり、データと合いません'}。"
    if all(not low <= g <= high for g in guesses):
        study.notes.append("比べた仮説は、どれも95%の幅の外です。「ましなほう」が選ばれただけで、どちらも合っていません。")
    study.notes.append(f"{family.name}を仮定した結果です。尤度は「データの起きやすさ」で、仮説が正しい確率ではありません。")
    study.finish(verdict, lines, dist=key, estimate=mean, low=low, high=high, log_likelihood=[{"value": g, "log": logs[g]} for g in guesses], count=len(x))


if __name__ == "__main__":
    main()
