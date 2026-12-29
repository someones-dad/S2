"""母集団平均の解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

BOX = [0.08, 0.25, 0.86, 0.57]


def whole(path):
    import numpy as np
    from analyze import sample_size

    rng = np.random.default_rng(3)
    x = np.sort(np.clip(rng.gamma(4, 5, 400), 0, 60))
    mean, order = x.mean(), rng.permutation(400)
    grid = np.array([(i % 40, i // 40) for i in range(400)])
    need = {m: sample_size(x.std(), m, 400) for m in (1, 2, 4)}
    draws = {m: np.array([rng.choice(x, k, replace=False).mean() for _ in range(300)]) for m, k in need.items()}

    height = rng.uniform(-.25, .25, 300)

    def people(fig, p, picked=0):
        ax = fig.add_axes(BOX)
        shown = int(400 * ease(p))
        pick = np.isin(np.arange(400), order[:picked])
        size = 14 + 3.2 * x[order]
        ax.scatter(*grid[:shown].T, s=size[:shown], color=np.where(pick[:shown], ds.ORANGE, ds.BLUE) if picked else ds.BLUE, alpha=.75, lw=0)
        ax.set(xlim=(-1, 40), ylim=(-.8, 9.8))
        ax.axis("off")

    def level(fig, p):
        ax = fig.add_axes(BOX)
        t = ease(p)
        ax.bar(range(400), x + (mean - x) * t, width=1, color=ds.BLUE, alpha=.55)
        ax.axhline(mean, color=ds.ORANGE, lw=3)
        ax.text(4, mean + 1.5, f"母集団平均 {mean:.1f}時間", color=ds.ORANGE, fontsize=18)
        ax.set(xlabel="社員（残業時間の短い順）", ylabel="残業時間", ylim=(0, 60), xticks=[])

    def sample(fig, p):
        ax = fig.add_axes([.2, .25, .74, .57])
        for i, (m, d) in enumerate(draws.items()):
            k = max(2, int(300 * part(p, i * .25, .5 + i * .25)))
            ax.scatter(d[:k], i + height[:k], s=16, color=ds.BLUE, alpha=.45, lw=0)
            ax.plot([mean - m, mean + m], [i + .36] * 2, color=ds.ORANGE, lw=4)
        ax.axvline(mean, color=ds.ORANGE, lw=2)
        ax.set_yticks(range(3), [f"{need[m]}人を調査\n（目標±{m}時間）" for m in draws])
        ax.set(xlabel="調べた人だけの平均（時間）", ylim=(-.6, 2.7))

    m = Movie(path)
    m.scene("1. 知りたい対象の全てを、母集団という", "点が1人の社員、大きさが残業時間です。この会社の400人全員が、ここでの母集団です。", people, 2, 3)
    m.scene("2. 全員の値をならした高さが、母集団平均", "多い人の分を少ない人に回して、全員を同じ高さにします。\n全員分のデータがあるので、この値に推定の誤差はありません。", level, 4, 4)
    m.scene("3. 全員は調べられないとき、一部を抜き出す", f"オレンジが、無作為に選んだ{need[2]}人です。この人たちの平均から、全体の平均を見積もります。", lambda f, p: people(f, 1, int(need[2] * ease(p))), 2.5, 3)
    m.scene("4. 調べる人数で、外れ方が決まる", "1点が1回の調査です。人数を増やすほど、平均は本当の値の近くに集まります。\nオレンジの幅に95%が入るように、必要な人数を計算しています。", sample, 5, 5, poster=True)
    return m.close()


if __name__ == "__main__":
    build({"whole": whole}, Path(__file__).resolve().parents[1] / "assets")
