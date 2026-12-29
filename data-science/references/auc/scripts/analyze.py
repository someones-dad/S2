"""AUC: 予測が、見つけたい側を上に並べられるかを0〜1の数にする。複数の予測の差も調べる。

例: python analyze.py results/test_predictions.csv --out auc
    python analyze.py results_a/test_predictions.csv --compare results_b/test_predictions.csv --out auc
    python analyze.py data.csv --actual 解約 --positive はい --column 契約月数 --low --out auc
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from ranking import ROW, Scores, curve, delong, grade, interval, options, warn_auc  # noqa: E402
from stats_tools import Study, chance, names  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

COLORS = [ds.BLUE, ds.ORANGE, ds.AQUA, "#7a5cc2", "#8a8a8a"]


def extra(p) -> None:
    options(p)
    p.add_argument("--compare", help="同じデータを予測した、別のモデルの test_predictions.csv")
    p.add_argument("--by", help="この列のグループごとにもAUCを出す")


def join(study: Study, first: str) -> None:
    """別のモデルの予測を、行番号で突き合わせて横に並べる。"""
    a = study.args
    other = study.read(a.compare)
    actual = a.actual or "実際"
    if actual not in other or first not in other or ROW not in other or ROW not in study.df:
        ds.fail(f"--compare には、同じ手順で作った test_predictions.csv を指定してください（列「{ROW}」「{actual}」「{first}」が必要）。")
    if other[ROW].duplicated().any() or study.df[ROW].duplicated().any():
        ds.fail(f"「{ROW}」に重複があり、突き合わせられません。")
    title = [Path(p).resolve().parent.name if Path(a.data).name == Path(a.compare).name else Path(p).stem for p in (a.data, a.compare)]
    if title[0] == title[1]:
        title = ["1つ目", "2つ目"]
    both = study.df.merge(other[[ROW, actual, first]], on=ROW, suffixes=("", "（比較）"))
    if len(both) < len(study.df) or len(both) < len(other):
        study.notes.append(f"両方にある{len(both):,}件だけで比べました（{len(study.df):,}件と{len(other):,}件）。")
    if both.empty or (both[actual].astype(str) != both[f"{actual}（比較）"].astype(str)).any():
        ds.fail("2つのファイルで、同じ行の実際の結果が一致しません。同じデータ・同じ分割の予測どうしを比べてください。")
    study.df = both.rename(columns={first: title[0], f"{first}（比較）": title[1]})
    a.column = ",".join(title)


def several(study: Study, scores: Scores) -> None:
    """3種類以上の分類。1種類ずつ「それか、それ以外か」のAUCを求めて平均する。"""
    kinds = [k for k in scores.probability if (scores.label == k).sum() >= 5]
    if len(kinds) < len(scores.kinds):
        study.notes.append("件数が5件に満たないか、確率の列がない種類は除きました。")
    if not kinds:
        ds.fail("--positive と --column で、見つけたい側の値と、予測の列を指定してください。")
    rows, value = [], {}
    for k in kinds:
        y = (scores.label == k).to_numpy().astype(int)
        auc, cov = delong(y, study.number(scores.probability[k]).to_numpy()[:, None])
        value[k] = float(auc[0]), *interval(float(auc[0]), float(cov[0, 0]) ** .5)
        rows.append([k, f"{auc[0]:.3f}", f"{value[k][1]:.3f} 〜 {value[k][2]:.3f}", f"{y.sum():,}件"])
    mean = float(np.mean([v[0] for v in value.values()]))
    worst = min(value, key=lambda k: value[k][0])
    fig, ax = study.plt.subplots(figsize=(7, .5 * len(kinds) + 1.6))
    for i, k in enumerate(kinds):
        ax.plot(value[k][1:], [i, i], color=ds.BLUE, lw=3)
        ax.scatter(value[k][0], i, color=ds.BLUE, s=60, zorder=3)
    ax.axvline(.5, color=ds.SUB, ls="--", lw=1.5)
    ax.set_yticks(range(len(kinds)), kinds)
    ax.set(xlabel="AUC（破線は当てずっぽう）", ylim=(len(kinds) - .5, -.5))
    study.report.figure(fig, "auc.png", "種類ごとのAUC", "その種類を、ほかの全ての種類と見分けられるかです。横線は95%区間です。")
    study.report.table(["種類", "AUC", "95%区間", "件数"], rows)
    study.size = f"{len(study.df):,}件・{len(kinds)}種類"
    warn_auc(study, mean, 1)
    study.finish(f"{len(kinds)}種類の平均AUCは {mean:.3f} です。最も見分けにくいのは「{worst}」（{value[worst][0]:.3f}）です。",
                 [f"{r[0]}: {r[1]}（95%区間 {r[2].replace(' ', '')}）" for r in rows[:10]], macro_auc=mean, auc={k: v[0] for k, v in value.items()})


def main() -> None:
    study = Study(__doc__, "AUC", extra)
    a = study.args
    scores = Scores(study)
    if len(scores.kinds) > 2 and not a.positive and not a.column:
        if a.compare or a.by:
            ds.fail(f"3種類以上の分類では、--positive で見つけたい側を1つ指定してください。値: {', '.join(scores.kinds)}")
        return several(study, scores)
    positive = scores.positive()
    if a.compare:
        if len(names(a.column or "")) > 1:
            ds.fail("--compare と、複数の --column は同時に使えません。")
        join(study, scores.columns(positive)[0])
        scores = Scores(study)
    columns = scores.columns(positive)
    if len(columns) > 5:
        ds.fail("一度に比べられるのは5つまでです。")
    y, score = scores.take(columns, positive)
    auc, cov = delong(y, score)
    share = y.mean()
    se = np.sqrt(np.diag(cov))
    ends = [interval(v, e) for v, e in zip(auc, se)]
    precise = [float(average_precision_score(y, score[:, j])) for j in range(len(columns))]
    order = np.argsort(-auc)
    top = int(order[0])

    fig, axes = study.plt.subplots(1, 2, figsize=(10, 4.6))
    axes[0].plot([0, 1], [0, 1], color="#a5a5a5", ls="--", lw=1.5)
    for j, name in enumerate(columns):
        _, wrong, found = curve(y, score[:, j])
        axes[0].plot(wrong, found, color=COLORS[j], lw=2.5, label=f"{name}  {auc[j]:.3f}")
        if len(columns) == 1:
            axes[0].fill_between(wrong, found, color=ds.PALE, alpha=.6, lw=0)
        axes[1].plot(ends[j], [j, j], color=COLORS[j], lw=4)
        axes[1].scatter(auc[j], j, color=COLORS[j], s=80, zorder=3)
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].set(xlim=(-.02, 1.02), ylim=(-.02, 1.02), xlabel="空振りの割合", ylabel="見つけた割合", title="ROC曲線（下の面積がAUC）", aspect="equal")
    axes[1].axvline(.5, color=ds.SUB, ls="--", lw=1.5)
    axes[1].set_yticks(range(len(columns)), columns)
    axes[1].set(ylim=(len(columns) - .5, -.5), xlabel="AUCと95%区間（破線は当てずっぽう）", title="偶然の幅を付けた比較")
    fig.tight_layout()
    study.report.figure(fig, "auc.png", "見分けの良さ", "AUCは、曲線の下の面積です。「見つけたい側」と「それ以外」から1件ずつ選んだとき、前者の点数が高い確率にあたります。")
    study.report.table(["予測", "AUC", "95%区間", "PR-AUC", "PR-AUCの基準"],
                       [[columns[j], f"{auc[j]:.3f}", f"{ends[j][0]:.3f} 〜 {ends[j][1]:.3f}", f"{precise[j]:.3f}", f"{share:.3f}"] for j in order])

    lines, extra_result = [], {}
    if len(columns) == 1:
        low, high = ends[0]
        z = (auc[0] - .5) / se[0] if se[0] else np.inf
        verdict = (f"AUCは {auc[0]:.3f} で、「{positive}」をそれ以外と{grade(auc[0])}見分けています。" if low > .5
                   else f"AUCは {auc[0]:.3f} で、当てずっぽう（0.5）より良いとは言えません。")
        lines.append(f"95%区間 {low:.3f}〜{high:.3f}（0.5と違うかのp値 {chance(2 * stats.norm.sf(abs(z)))}）")
        lines.append(f"意味: 「{positive}」とそれ以外を1件ずつ選ぶと、{auc[0]:.0%}の確率で「{positive}」の点数が高い")
    else:
        rows, gaps = [], {}
        for j in order[1:]:
            gap, width = auc[top] - auc[j], max(cov[top, top] + cov[j, j] - 2 * cov[top, j], 0) ** .5
            p = 2 * stats.norm.sf(gap / width) if width > 1e-12 else float(gap < 1e-12)
            p = min(1.0, p * (len(columns) - 1))  # 比べる数だけ、偶然の差が出やすくなる分を直す
            gaps[int(j)] = p
            rows.append([f"{columns[top]} − {columns[j]}", f"{gap:+.3f}", f"{gap - 1.96 * width:+.3f} 〜 {gap + 1.96 * width:+.3f}", chance(p)])
        second = int(order[1])
        verdict = (f"AUCが最も高いのは「{columns[top]}」（{auc[top]:.3f}）で、次の「{columns[second]}」（{auc[second]:.3f}）との差は偶然とは言いにくい大きさです。" if gaps[second] < .05
                   else f"AUCが最も高いのは「{columns[top]}」（{auc[top]:.3f}）ですが、次の「{columns[second]}」（{auc[second]:.3f}）との差は偶然の範囲です。")
        if ends[top][0] <= .5:
            verdict = f"どの予測も、当てずっぽう（0.5）より良いとは言えません（最高で {auc[top]:.3f}）。"
        study.report.heading("差は偶然か", "同じデータを予測しているので、当たり外れの重なりを考えに入れて比べています（DeLongの方法）。区間が0をまたげば、差があるとは言えません。")
        study.report.table(["比べた組", "AUCの差", "95%区間", "p値"], rows)
        lines += [f"{columns[j]}: {auc[j]:.3f}（95%区間 {ends[j][0]:.3f}〜{ends[j][1]:.3f}）" for j in order]
        lines += [f"差 {r[0]}: {r[1]}（{r[2].replace(' ', '')}、p値 {r[3]}）" for r in rows]
        extra_result["p"] = {columns[j]: float(p) for j, p in gaps.items()}
    lines.append(f"PR-AUC {precise[top]:.3f}（基準は「{positive}」の割合 {share:.3f}）")
    if a.by:
        key = scores.frame[study.need(a.by)].astype(str).to_numpy()[scores.keep]
        rows, inside = [], []
        for name in pd.Series(key).value_counts().index[:12]:
            pick = key == name
            count = int(y[pick].sum()), int(pick.sum() - y[pick].sum())
            if min(count) < 5:
                rows.append([name, "-", "件数不足", *count])
                continue
            v, c = delong(y[pick], score[pick][:, [top]])
            low, high = interval(float(v[0]), float(c[0, 0]) ** .5)
            inside.append((float(v[0]), count[0] * count[1], name))
            rows.append([name, f"{v[0]:.3f}", f"{low:.3f} 〜 {high:.3f}", *count])
        study.report.heading(f"「{a.by}」ごとのAUC", f"「{columns[top]}」の、グループの中だけでの見分けの良さです。")
        study.report.table([a.by, "AUC", "95%区間", positive, "それ以外"], rows)
        if inside:
            within = sum(v * w for v, w, _ in inside) / sum(w for _, w, _ in inside)
            worst = min(inside)
            lines.append(f"「{a.by}」ごとでは、最低が「{worst[2]}」の {worst[0]:.3f}")
            if auc[top] - within > .05:
                study.notes.append(f"グループの中だけで見ると、平均 {within:.3f} に下がります。全体の成績の一部は、グループの違いを当てただけです。")
            extra_result["by"] = {n: v for v, _, n in inside}
    if share < .1:
        study.notes.append(f"「{positive}」は{share:.1%}と少数です。AUCが高くても空振りの件数は多くなりうるので、PR-AUCも見てください。")
    warn_auc(study, float(auc[top]), ends[top][1])
    study.settings["見つけたい側"] = positive
    study.finish(verdict, lines, auc={columns[j]: float(auc[j]) for j in range(len(columns))}, interval={columns[j]: list(ends[j]) for j in range(len(columns))},
                 pr_auc=dict(zip(columns, precise)), positive=positive, share=float(share), **extra_result)


if __name__ == "__main__":
    main()
