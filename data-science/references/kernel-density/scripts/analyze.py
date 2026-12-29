"""カーネル密度推定: 分布の型を決めずに、値の分布をなめらかな曲線で表し、山の数と位置を調べる。

例: python analyze.py data.csv --column 来店時刻 --out results
    python analyze.py data.csv --column 所要時間 --by 曜日 --out results
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from stats_tools import Study, s  # noqa: E402

import numpy as np  # noqa: E402
from distributions import choose_width, kernel_log, silverman  # noqa: E402


def peaks(grid, density) -> list[int]:
    """曲線の山の位置。両側の谷より、最大の高さの5%以上高いものだけを数える。"""
    from scipy.signal import find_peaks
    padded = np.concatenate([[0], density, [0]])
    return [int(i) - 1 for i in find_peaks(padded, prominence=.05 * density.max())[0]]


def main() -> None:
    def options(p):
        p.add_argument("--by", help="グループごとの分布を重ねる列")
        p.add_argument("--width", type=float, help="帯域幅。省略すると、1件抜きの当てはまりで決める")
        p.add_argument("--lower", type=float, help="これより小さい値はありえない、という下限（例: 0）")

    study = Study(__doc__, "カーネル密度推定", options)
    x, a = study.values(least=20), study.args
    lower = a.lower
    if lower is not None and x.min() < lower:
        ds.fail(f"--lower {lower:g} より小さい値（{x.min():g}）があります。")
    if lower is None and x.min() >= 0 and np.mean(x < .3 * x.std()) > .05:
        lower = 0.0
        study.notes.append("0の近くに値が多く、負の値がないため、下限を0として計算しました。")
    if a.width is not None and a.width <= 0:
        ds.fail("--width には0より大きい値を指定してください。")
    best, widths, score = choose_width(x, study.rng, lower)
    h = a.width or best
    start = lower if lower is not None else x.min() - 3 * h
    grid = np.linspace(start, x.max() + 3 * h, 800)
    use = x if len(x) <= 20000 else study.rng.choice(x, 20000, replace=False)
    density = np.exp(kernel_log(grid, use, h, lower))
    top = peaks(grid, density)
    # 件数の偶然でできた山かどうかを、抜き出し直しで確かめる
    draws = [len(peaks(grid[::4], np.exp(kernel_log(grid[::4], study.rng.choice(use, min(len(use), 2000)), h, lower)))) for _ in range(60)]
    steady = float(np.mean([d == len(top) for d in draws]))

    fig, ax = study.plt.subplots(figsize=(8.5, 4))
    ax.hist(x, bins=min(60, max(12, int(len(x) ** .5))), density=True, color="#e6e6e6", edgecolor="white")
    ax.plot(grid, density, color=ds.BLUE, lw=2.8)
    for i in top:
        ax.annotate(s(grid[i]), (grid[i], density[i]), xytext=(0, 7), textcoords="offset points", ha="center", color=ds.BLUE)
    ax.set(xlabel=study.name, ylabel="確率密度", ylim=(0, density.max() * 1.15))
    study.report.figure(fig, "density.png", "値の分布", "灰色はヒストグラム、青がカーネル密度推定です。数字は山の頂上の位置です。")
    fig, ax = study.plt.subplots(figsize=(8.5, 3.6))
    for k, color, text in ((h / 4, "#bdbdbd", "幅を1/4に"), (h * 4, ds.ORANGE, "幅を4倍に"), (h, ds.BLUE, "採用した幅")):
        ax.plot(grid, np.exp(kernel_log(grid, use, k, lower)), color=color, lw=2.4 if k == h else 1.6, label=text)
    ax.set(xlabel=study.name, ylabel="確率密度")
    ax.legend(frameon=False)
    study.report.figure(fig, "width.png", "帯域幅を変えた場合", "幅が狭いと偶然のでこぼこを拾い、広いと本当の山までならしてしまいます。")
    if a.by:
        found = study.groups(a.by, 20)
        fig, ax = study.plt.subplots(figsize=(8.5, 4))
        colors = [ds.BLUE, ds.ORANGE, ds.AQUA, ds.INK, "#8d6cc9", "#b08a00"]
        if len(found) > 6:
            study.notes.append("図には、件数の多い6グループだけを重ねました。")
        for (k, v), color in zip(found.items(), colors):
            width = silverman(v) if np.ptp(v) else h
            ax.plot(grid, np.exp(kernel_log(grid, v, width, lower)), color=color, lw=2.2, label=f"{k}（{len(v)}件）")
        ax.set(xlabel=study.name, ylabel="確率密度")
        ax.legend(frameon=False)
        study.report.figure(fig, "groups.png", f"{a.by}ごとの分布", "どの曲線も面積は1です。件数の違いは高さに表れません。")
    np.savetxt(study.out / "density.csv", np.column_stack([grid, density]), delimiter=",", header="value,density", comments="", fmt="%.8g")
    places = "、".join(s(grid[i]) for i in top)
    verdict = f"「{study.name}」の分布には、山が{len(top)}つあります（{places} 付近）。" if len(top) > 1 else f"「{study.name}」の分布は、{places} 付近を頂上とする1つの山です。"
    if len(top) > 1:
        verdict += "性質の違う集団が混ざっている可能性があります。" if steady >= .8 else "ただし、偶然の山が混ざっているかもしれません。"
    if len(np.unique(x)) < .2 * len(x):
        study.notes.append("同じ値が何度も現れています。とびとびの値なら、山の数は棒グラフでも確かめてください。")
    study.settings["帯域幅"] = f"{h:.4g}"
    study.finish(verdict, [f"帯域幅 {s(h)}（{'指定' if a.width else '1件抜きの当てはまりで選択'}。目安の式では {s(silverman(x))}）",
                           f"データを抜き出し直しても山の数が同じだった割合: {steady:.0%}"],
                 peaks=[float(grid[i]) for i in top], width=h, steady=steady, lower=lower, count=len(x))


if __name__ == "__main__":
    main()
