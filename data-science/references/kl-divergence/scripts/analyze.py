"""カルバック・ライブラー情報量: 2つのデータの分布が、列ごとにどれだけ違うかを1つの数で表す。

例: python analyze.py 先月.csv --compare 今月.csv --out results
    python analyze.py customers.csv --by 解約 --base いいえ --column 契約月数,プラン --out results
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from stats_tools import Study, comparing, s  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BINS = 10


def shares(a: pd.Series, b: pd.Series) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """2つの列を同じ区切りで数えた割合。数値は基準の10等分点、カテゴリは種類ごと（多い順に30まで）。"""
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b) and pd.concat([a, b]).nunique() > BINS:
        edges = np.unique(np.nanpercentile(a, np.linspace(0, 100, BINS + 1)[1:-1]))
        cut = lambda v: np.bincount(np.searchsorted(edges, v.dropna(), "right"), minlength=len(edges) + 1)  # noqa: E731
        names = [f"{s(edges[0])}未満", *(f"{s(p)}〜{s(q)}" for p, q in zip(edges, edges[1:])), f"{s(edges[-1])}以上"]
        p, q = cut(a), cut(b)
    else:
        text = [v.dropna().map(lambda t: f"{t:g}" if isinstance(t, (float, np.floating)) else str(t)) for v in (a, b)]
        names = list(pd.concat(text).value_counts().index)
        head = names[:30]
        count = [v.where(v.isin(head), "その他").value_counts() for v in text]
        names = head + (["その他"] if len(names) > 30 else [])
        p, q = (c.reindex(names, fill_value=0).to_numpy() for c in count)
    if a.isna().any() or b.isna().any():
        names, p, q = [*names, "（欠損）"], np.append(p, a.isna().sum()), np.append(q, b.isna().sum())
    return p, q, names


def divergence(p, q) -> float:
    """KL(p‖q)。0件の区切りで無限大にならないよう、各区切りに0.5件を足す。p と q は件数（最後の軸が区切り）。"""
    p, q = p + .5, q + .5
    p, q = p / p.sum(-1, keepdims=True), q / q.sum(-1, keepdims=True)
    return (p * np.log(p / q)).sum(-1)


def main() -> None:
    study = Study(__doc__, "カルバック・ライブラー情報量", comparing)
    base, other, first, second = study.two()
    rows = []
    for name in base:
        a, b = base[name], other[name]
        if a.dropna().empty or b.dropna().empty or max(a.astype(str).nunique() / len(a), 0) > .5 and not pd.api.types.is_numeric_dtype(a):
            study.notes.append(f"「{name}」は、空か、種類が多すぎる（IDや文章）ため除きました。")
            continue
        p, q, names = shares(a, b)
        value, back = float(divergence(q, p)), float(divergence(p, q))
        # 2つが同じ分布でも、件数の偶然でこの程度の値になる
        pool = (p + q) / (p + q).sum()
        chance = float(np.percentile(divergence(study.rng.multinomial(q.sum(), pool, 500), study.rng.multinomial(p.sum(), pool, 500)), 95))
        rows.append({"name": name, "kl": value, "reverse": back, "chance": chance, "different": value > chance,
                     "base": p / p.sum(), "other": q / q.sum(), "bins": names})
    if not rows:
        ds.fail("比べられる列がありません。--column で列を指定してください。")
    rows.sort(key=lambda r: -r["kl"])
    found = [r for r in rows if r["different"]]
    big = [r for r in found if r["kl"] >= .1]

    show = rows[:20]
    fig, ax = study.plt.subplots(figsize=(8, 1.2 + .42 * len(show)))
    ax.barh(range(len(show)), [r["kl"] for r in show], color=[ds.BLUE if r["different"] else "#c9c9c9" for r in show], height=.6)
    ax.scatter([r["chance"] for r in show], range(len(show)), marker="|", s=220, color=ds.ORANGE, lw=2.5, zorder=3, label="偶然でも出る大きさ")
    ax.set_yticks(range(len(show)), [r["name"] for r in show])
    ax.invert_yaxis()
    ax.set(xlabel=f"「{first}」から見た「{second}」の違い（KL情報量）")
    ax.legend(frameon=False, loc="lower right")
    study.report.figure(fig, "columns.png", "列ごとの違い", "青は、偶然では説明できない違いです。灰色は、偶然の範囲です。")
    for r in show[:3]:
        k = len(r["bins"])
        fig, ax = study.plt.subplots(figsize=(8.5, 3.4))
        ax.bar(np.arange(k) - .2, r["base"], .4, color="#bdbdbd", label=first)
        ax.bar(np.arange(k) + .2, r["other"], .4, color=ds.BLUE, label=second)
        ax.set_xticks(range(k), r["bins"], rotation=35 if k > 5 else 0, ha="right" if k > 5 else "center")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.legend(frameon=False)
        study.report.figure(fig, f"column{len(study.report.parts)}.png", f"「{r['name']}」の割合の比較", f"KL情報量 {r['kl']:.3f}。どの区切りで差が出ているかを見ます。")
    study.report.heading("全ての列")
    study.report.table(["列", f"{second} の {first} からの違い", "逆向き", "偶然でも出る大きさ", "判定"],
                       [[r["name"], f"{r['kl']:.4f}", f"{r['reverse']:.4f}", f"{r['chance']:.4f}", "違う" if r["different"] else "偶然の範囲"] for r in rows])
    if not found:
        verdict = f"「{first}」と「{second}」の分布に、偶然を超える違いは見つかりませんでした（{len(rows)}列）。"
    else:
        verdict = f"{len(rows)}列のうち{len(found)}列で、「{first}」と「{second}」の分布が違います。" + (
            f"特に違うのは{'、'.join('「' + r['name'] + '」' for r in big[:3])}です。" if big else "ただし、どの違いも小さめ（0.1未満）です。")
    if len(rows) > 10:
        study.notes.append("列が多いと、違いがなくても20列に1列ほどは偶然の範囲を超えます。値の大きい列から確かめてください。")
    study.notes.append("KL情報量は、比べる向きで値が変わります。「違いの大きさ」の目安で、原因や良し悪しは示しません。")
    study.finish(verdict, [f"{r['name']}: {r['kl']:.3f}（偶然でも {r['chance']:.3f} まで出る）" for r in rows[:8]], base=first, other=second,
                 columns=[{k: r[k] for k in ("name", "kl", "reverse", "chance")} | {"different": bool(r["different"])} for r in rows])


if __name__ == "__main__":
    main()
