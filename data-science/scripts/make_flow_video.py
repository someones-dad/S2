"""データ分析の流れの解説動画を作る。どの図も、実際に計算した結果を描いている。

例: python make_videos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ds_common as ds  # noqa: E402
from video_kit import Movie, build, ease, part  # noqa: E402

BOX = [0.08, 0.25, 0.86, 0.57]


def flow(path):
    import numpy as np
    from distributions import kernel_log, silverman

    sys.path.insert(0, str(ds.REFERENCES / "stl" / "scripts"))
    from analyze import stl

    rng = np.random.default_rng(2)
    week = np.array([-6, -9, -5, -1, 3, 12, 6.])
    n = 175
    x = 60 + .12 * np.arange(n) + np.tile(week, 25) + rng.normal(0, 3, n)
    train = n - 14
    trend, season, _ = stl(x[:train], 7)
    level = np.polyfit(np.arange(28), trend[-28:], 1)
    ahead = np.arange(14)
    guess = np.polyval(level, 28 + ahead) + season[-7:][ahead % 7]
    simple = np.full(14, x[train - 1])
    actual = x[train:]
    ours, base = abs(guess - actual).mean(), abs(simple - actual).mean()
    spread = np.std(x[:train] - trend - season, ddof=1)
    steps = ["特徴", "分布", "前処理", "特徴量", "モデル", "評価", "決定"]

    def bar(fig, now):
        for i, s in enumerate(steps):
            fig.text(.05 + i * .128, .845, f"{i + 1}. {s}", fontsize=15, color="white" if i == now else ds.SUB, va="center",
                     bbox={"boxstyle": "square,pad=.45", "fc": ds.BLUE if i == now else "#efefef", "ec": "none"})

    def scene(now, draw):
        def inner(fig, p):
            bar(fig, now)
            draw(fig, p)
        return inner
    LOW = [.08, .25, .86, .5]

    def know(fig, p):
        ax = fig.add_axes(LOW)
        k = max(2, int(train * ease(p)))
        ax.plot(x[:k], color=ds.BLUE, lw=2)
        m, s = x[:train].mean(), x[:train].std(ddof=1)
        if p == 1:
            ax.axhline(m, color=ds.ORANGE, lw=3)
            ax.axhspan(m - s, m + s, color=ds.ORANGE, alpha=.15)
            ax.text(2, 91, f"平均 {m:.0f}個　標準偏差 {s:.0f}個", fontsize=18, color=ds.ORANGE)
        ax.set(xlim=(0, train), ylim=(40, 97), xlabel="日", ylabel="弁当の販売数")

    def shape(fig, p):
        ax = fig.add_axes(LOW)
        g = np.linspace(40, 100, 300)
        d = np.exp(kernel_log(g, x[:train], silverman(x[:train])))
        ax.hist(x[:train], np.arange(40, 101, 3), density=True, color="#e2e2e2", edgecolor="white")
        ax.plot(g[:max(2, int(300 * ease(p)))], d[:max(2, int(300 * ease(p)))], color=ds.BLUE, lw=4)
        ax.set(xlabel="弁当の販売数", yticks=[], ylabel="出やすさ")

    def prepare(fig, p):
        for i, (v, name, color) in enumerate(((trend, "傾向", ds.BLUE), (season, "曜日の波", ds.ORANGE))):
            ax = fig.add_axes([.08, .53 - .28 * i, .86, .2])
            ax.plot(v[:max(2, int(train * part(p, i * .4, .6 + i * .4)))], color=color, lw=2.5)
            ax.set(xlim=(0, train), ylim=(v.min() - 2, v.max() + 2), xticks=[], yticks=[])
            ax.set_title(name, loc="left", fontsize=17, color=color)

    def feature(fig, p):
        ax = fig.add_axes([.08, .22, .86, .54])
        ax.axis("off")
        heads = ["日", "曜日", "7日前の販売数", "直近7日の平均", "販売数（正解）"]
        ax.set(xlim=(0, 5), ylim=(-.2, 5.6))
        for j, h in enumerate(heads):
            if p > j / 6:
                ax.text(j + .5, 5, h, ha="center", fontsize=17, color=ds.ORANGE if 0 < j < 4 else ds.SUB)
                for i in range(4):
                    d = 140 + i
                    ax.text(j + .5, 3.9 - i, [f"{d}", "月火水木金土日"[d % 7], f"{x[d - 7]:.0f}", f"{x[d - 7:d].mean():.0f}", f"{x[d]:.0f}"][j], ha="center", fontsize=20)

    def model(fig, p, check=False):
        ax = fig.add_axes(LOW)
        ax.plot(range(train - 42, train), x[train - 42:train], color=ds.BLUE, lw=2.5, label="過去の販売数")
        k = max(1, int(14 * ease(p))) if not check else 14
        ax.plot(range(train, train + k), guess[:k], color=ds.ORANGE, lw=4, label="予測")
        if check:
            c = max(1, int(14 * ease(p)))
            ax.scatter(range(train, train + c), actual[:c], color=ds.INK, s=55, zorder=4, label="実際")
            ax.plot(range(train, train + 14), simple, color="#a5a5a5", lw=2.5, ls="--", label="前日と同じと答える予測")
        ax.axvline(train - .5, color=ds.SUB, lw=1)
        ax.legend(frameon=False, fontsize=14, loc="upper left", ncol=4)
        ax.set(xlim=(train - 42, train + 14), ylim=(52, 108), xlabel="日", ylabel="弁当の販売数")

    def decide(fig, p):
        ax = fig.add_axes(LOW)
        order = np.ceil(guess[:7] + spread)
        ax.bar(range(7), guess[:7], color=ds.ORANGE, alpha=.45, width=.6)
        ax.bar(range(7), (order - guess[:7]) * ease(p), bottom=guess[:7], color=ds.BLUE, width=.6)
        if p == 1:
            for i, v in enumerate(order):
                ax.text(i, v + 1.5, f"{v:.0f}個", ha="center", fontsize=19)
        ax.set_xticks(range(7), [f"{'月火水木金土日'[(train + i) % 7]}曜" for i in range(7)])
        ax.set(ylim=(0, 115), ylabel="仕込む数")

    assert ours < .7 * base
    m = Movie(path)
    m.scene("1. 特徴: 平均とばらつきを見る", "弁当屋が「明日から何個作るか」を決める例です。まず、ふつうの日の数と、\nその上下の幅をつかみます。", scene(0, know), 3, 4)
    m.scene("2. 分布: どの値が、どれだけ出やすいか", "数の出やすさを曲線にします。極端に多い日や、2つの山がないかを確かめます。", scene(1, shape), 2.5, 3.5)
    m.scene("3. 前処理: 傾向と、曜日の波に分ける", "時系列では、伸びと周期を先に分けておくと、それぞれの動きが見やすくなります。", scene(2, prepare), 3.5, 3)
    m.scene("4. 特徴量: 手がかりの列を作る", "予測に役立ちそうな情報を、1日1行の表にします。オレンジが、作った列です。", scene(3, feature), 3, 3.5)
    m.scene("5. モデル: 規則を学ばせて、予測する", "最後の2週間は隠しておき、それより前のデータだけで学ばせます。", scene(4, model), 2.5, 3)
    m.scene("6. 評価: 隠しておいた答えと比べる", f"外れの平均は{ours:.1f}個でした。「前日と同じ」と答える単純な予測は{base:.1f}個です。\n単純な方法に勝っているので、使う意味があります。", scene(5, lambda f, p: model(f, p, True)), 3, 5, poster=True)
    m.scene("7. 決定: 予測を、行動に変える", "予測の数（オレンジ）に、外れたときの備え（青）を足して、仕込む数を決めます。\n結果が出たら、また最初に戻ってデータを見直します。", scene(6, decide), 2.5, 5)
    return m.close()


if __name__ == "__main__":
    assets = Path(__file__).resolve().parents[1] / "assets"
    build({"flow": flow}, assets, assets / "flow.html")  # このあと build_index.py を実行すると、一覧ページに入る
