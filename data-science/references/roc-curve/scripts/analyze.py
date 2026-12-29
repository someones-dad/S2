"""ROC曲線: しきい値を動かしたときの「見つけた割合」と「空振りの割合」を描き、しきい値を決める。

例: python analyze.py results/test_predictions.csv --out roc
    python analyze.py results/test_predictions.csv --cost-miss 5000 --cost-false 500 --out roc
    python analyze.py data.csv --actual 不良 --positive 1 --column 検査値 --min-found 0.95 --out roc
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from ranking import Scores, curve, delong, interval, options, pct, warn_auc  # noqa: E402
from stats_tools import Study, s  # noqa: E402

import numpy as np  # noqa: E402


def extra(p) -> None:
    options(p)
    p.add_argument("--cost-miss", type=float, help="見逃し1件の損失")
    p.add_argument("--cost-false", type=float, help="空振り1件の損失")
    p.add_argument("--min-found", type=float, help="最低限見つけたい割合（0〜1）")
    p.add_argument("--max-false", type=float, help="許せる空振りの割合（0〜1）")


def chooser(a, share: float):
    """しきい値の選び方。(説明, 曲線から位置を返す関数)"""
    if a.cost_miss is not None:
        weight = a.cost_miss * share, a.cost_false * (1 - share)
        return "損失の合計が最小", lambda wrong, found: int(np.argmin(weight[0] * (1 - found) + weight[1] * wrong))
    if a.min_found is not None:
        return f"{a.min_found:.0%}以上を見つける中で、空振りが最少", lambda wrong, found: int(np.argmax(found >= a.min_found - 1e-12))
    if a.max_false is not None:
        return f"空振り{a.max_false:.0%}以下の中で、最も多く見つける", lambda wrong, found: int(np.flatnonzero(wrong <= a.max_false + 1e-12)[-1])
    return "見つけた割合と空振りの割合の差が最大", lambda wrong, found: int(np.argmax(found - wrong))


def main() -> None:
    study = Study(__doc__, "ROC曲線", extra)
    a = study.args
    rules = [a.cost_miss is not None or a.cost_false is not None, a.min_found is not None, a.max_false is not None]
    if sum(rules) > 1:
        ds.fail("しきい値の決め方は、損失（--cost-miss と --cost-false）、--min-found、--max-false のどれか1つにしてください。")
    if rules[0] and (a.cost_miss is None or a.cost_false is None or min(a.cost_miss, a.cost_false) <= 0):
        ds.fail("--cost-miss と --cost-false は、両方を正の数で指定してください。")
    if any(v is not None and not 0 < v < 1 for v in (a.min_found, a.max_false)):
        ds.fail("割合は 0 より大きく 1 より小さい数で指定してください（80%なら 0.8）。")
    scores = Scores(study)
    positive = scores.positive()
    column = scores.columns(positive)
    if len(column) > 1:
        ds.fail("--column は1つだけ指定してください。複数の予測を比べるのは auc です。")
    y, score = scores.take(column, positive)
    x, share, sign = score[:, 0], y.mean(), -1 if a.low else 1
    if np.ptp(x) == 0:
        ds.fail(f"「{column[0]}」は全て同じ値で、しきい値を選べません。")
    auc, cov = delong(y, score)
    auc, (low, high) = float(auc[0]), interval(float(auc[0]), float(cov[0, 0]) ** .5)
    cut, wrong, found = curve(y, x)
    rule, choose = chooser(a, share)
    best = choose(wrong, found)
    side = "以下" if a.low else "以上"

    # 選んだデータで測ると良く見えすぎる。半分で選び、残り半分で測ることを繰り返す
    tried = []
    parts = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(300):
        first = np.concatenate([study.rng.permutation(p)[:len(p) // 2] for p in parts])
        rest = np.setdiff1d(np.arange(len(y)), first)
        c, w, f = curve(y[first], x[first])
        # 件数が半分なので、該当の割合は全体のものを使う
        t, picked = c[choose(w, f)], x[rest]
        tried.append([t, np.mean(picked[y[rest] == 1] >= t), np.mean(picked[y[rest] == 0] >= t)])
    tried = np.array(tried)
    honest = tried[:, 1:].mean(axis=0)
    spread = np.percentile(tried[:, 1:], [2.5, 97.5], axis=0)

    def line(i, name):
        n_found, n_wrong = round(found[i] * y.sum()), round(wrong[i] * (len(y) - y.sum()))
        precise = pct(n_found / (n_found + n_wrong)) if n_found + n_wrong else "-"
        return [name, "該当なし" if np.isinf(cut[i]) else f"{s(sign * cut[i])}{side}", pct(found[i]), pct(wrong[i]), precise, f"{n_found + n_wrong:,}件"]

    rows = [line(best, "選んだしきい値")]
    percent = x.min() >= 0 and x.max() <= 1 and not a.low
    if percent:
        rows.append(line(int(np.sum(cut >= .5)) - 1, "0.5（初期設定）"))
    rows += [line(int(np.argmax(found >= q)), f"{q:.0%}以上を見つける") for q in (.5, .7, .8, .9, .95)]

    fig, axes = study.plt.subplots(1, 2, figsize=(10, 4.6))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="#a5a5a5", ls="--", lw=1.5)
    ax.text(.62, .55, "当てずっぽう", color=ds.SUB, fontsize=10)
    ax.plot(wrong, found, color=ds.BLUE, lw=2.5, drawstyle="steps-post" if len(cut) < 200 else "default")
    ax.fill_between(wrong, found, color=ds.PALE, alpha=.5, lw=0)
    ax.scatter([wrong[best]], [found[best]], color=ds.ORANGE, s=80, zorder=4)
    ax.annotate(f"選んだ点\n{rows[0][1]}", (wrong[best], found[best]), xytext=(12, -34), textcoords="offset points", color=ds.ORANGE)
    ax.set(xlim=(-.02, 1.02), ylim=(-.02, 1.02), xlabel=f"空振りの割合（「{positive}」でないのに選んだ）", ylabel=f"見つけた割合（「{positive}」のうち選んだ）",
           title=f"ROC曲線（AUC {auc:.3f}）", aspect="equal")
    ax = axes[1]
    edges = np.linspace(x.min(), x.max(), 31)
    for k, color, name in ((0, "#a5a5a5", "それ以外"), (1, ds.BLUE, positive)):
        ax.hist(sign * x[y == k], np.sort(sign * edges), weights=np.full((y == k).sum(), 1 / (y == k).sum()), color=color, alpha=.6, label=name)
    if np.isfinite(cut[best]):
        ax.axvline(sign * cut[best], color=ds.ORANGE, lw=2)
    ax.set(xlabel=column[0], ylabel="それぞれの中での割合", title="点数の分布と、選んだしきい値")
    ax.legend(frameon=False)
    fig.tight_layout()
    study.report.figure(fig, "roc.png", "しきい値を動かしたときの成績",
                        "曲線が左上に近いほど、よく見分けています。右の図の2つの山が離れているほど、曲線は左上へふくらみます。")
    study.report.heading("しきい値ごとの成績", "見つける割合を上げると、空振りも増えます。「当たりの割合」は、選んだ人のうち本当に該当した割合です。")
    study.report.table(["決め方", "しきい値", "見つけた割合", "空振りの割合", "当たりの割合", "選ぶ件数"], rows)

    np.savetxt(study.out / "thresholds.csv", np.column_stack([sign * cut[1:], found[1:], wrong[1:]]), delimiter=",", fmt="%.6g", comments="",
               header="しきい値,見つけた割合,空振りの割合", encoding="utf-8-sig")
    if np.isinf(cut[best]):
        verdict = f"この条件では、だれも「{positive}」と判定しないのが最善です。"
    elif low <= .5:
        verdict = f"「{positive}」を見分けられているとは言えません（AUC {auc:.3f}、95%区間が0.5をまたぐ）。しきい値を決める段階ではありません。"
    else:
        verdict = f"しきい値を {rows[0][1]} にすると、「{positive}」の{pct(found[best])}を見つけ、空振りは{pct(wrong[best])}です（決め方: {rule}）。"
    lines = [f"選んだ人のうち本当に「{positive}」なのは {rows[0][4]}（{rows[0][5]}を選ぶ）",
             f"別のデータで使ったときの見込み: 見つける割合 {honest[0]:.0%}（{spread[0, 0]:.0%}〜{spread[1, 0]:.0%}）、空振り {honest[1]:.0%}（{spread[0, 1]:.0%}〜{spread[1, 1]:.0%}）",
             f"AUC {auc:.3f}（95%区間 {low:.3f}〜{high:.3f}）"]
    if percent:
        lines.append(f"初期設定の0.5なら、見つける割合 {rows[1][2]}、空振り {rows[1][3]}")
    if a.cost_miss is not None:
        def loss(i):
            return 1000 * (share * a.cost_miss * (1 - found[i]) + (1 - share) * a.cost_false * wrong[i])
        nobody, everyone = 1000 * share * a.cost_miss, 1000 * (1 - share) * a.cost_false
        lines.insert(1, f"1,000件あたりの損失 {loss(best):,.0f}（だれも選ばない {nobody:,.0f}、全員を選ぶ {everyone:,.0f}）")
    elif not any(rules):
        study.notes.append("見逃しと空振りを同じ重さとみなしました。損失の違いが分かれば --cost-miss と --cost-false、目標があれば --min-found か --max-false で決め直してください。")
    if a.min_found is not None and honest[0] < a.min_found - .005:
        study.notes.append(f"別のデータでは、目標の{a.min_found:.0%}を下回る見込みです。目標を高めに指定して、余裕を持たせてください。")
    if share < .1:
        study.notes.append(f"「{positive}」は全体の{share:.1%}です。空振りの割合が低くても、件数では多くなります。「当たりの割合」も必ず見てください。")
    warn_auc(study, auc, high)
    study.settings["見つけたい側"] = positive
    study.finish(verdict, lines, auc=auc, auc_interval=[low, high], positive=positive, threshold=None if np.isinf(cut[best]) else float(sign * cut[best]),
                 found=float(found[best]), false=float(wrong[best]), expected_found=float(honest[0]), expected_false=float(honest[1]), rule=rule)


if __name__ == "__main__":
    main()
