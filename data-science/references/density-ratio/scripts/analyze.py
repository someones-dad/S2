"""密度比推定: 相手のデータが基準の何倍出やすいかを、1件ごとに直接求める（uLSIF）。重み付けや、変わった行探しに使う。

例: python analyze.py 学習.csv --compare 運用.csv --out results
    python analyze.py customers.csv --by 解約 --base いいえ --column 契約月数,月額 --out results
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from stats_tools import Study, comparing, s  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CENTERS, LIMIT = 100, 5000


def encode(base: pd.DataFrame, other: pd.DataFrame, notes: list) -> tuple[np.ndarray, np.ndarray, list]:
    """数値は基準の平均と標準偏差でそろえ、カテゴリは0/1の列にする。"""
    left, right, used = [], [], []
    for name in base:
        a, b = base[name], other[name]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            a, b = a.astype(float), b.astype(float)
            middle, spread = a.median(), a.std()
            if not np.isfinite(spread) or spread == 0:
                notes.append(f"「{name}」は基準のデータで値が変わらないため除きました。")
                continue
            left.append(((a.fillna(middle) - a.mean()) / spread).to_numpy()[:, None])
            right.append(((b.fillna(middle) - a.mean()) / spread).to_numpy()[:, None])
        else:
            kinds = pd.concat([a, b]).astype(str).value_counts()
            if len(kinds) > 30:
                notes.append(f"「{name}」は種類が多い（{len(kinds)}種類）ため除きました。")
                continue
            for frame, side in ((a, left), (b, right)):
                side.append((frame.astype(str).to_numpy()[:, None] == kinds.index.to_numpy()[None]).astype(float))
        used.append(name)
    if not used:
        ds.fail("使える列がありません。--column で列を指定してください。")
    return np.hstack(left), np.hstack(right), used


def squared(a, b) -> np.ndarray:
    return np.maximum((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T, 0)


def fit(base, other, rng, sigma=None, lam=None):
    """密度比 other/base を、山の足し算で直接当てはめる。幅と罰の強さは、5分割の交差検証で選ぶ。"""
    centers = other[rng.choice(len(other), min(CENTERS, len(other)), replace=False)]
    A, B = squared(base, centers), squared(other, centers)
    typical = np.sqrt(np.median(B[B > 0]) / 2) if (B > 0).any() else 1.0

    def solve(a, b, lam):
        weight = np.linalg.solve(a.T @ a / len(a) + lam * np.eye(a.shape[1]), b.mean(0))
        return np.maximum(weight, 0)

    if sigma is None:
        fold_a, fold_b, best = rng.permutation(len(A)) % 5, rng.permutation(len(B)) % 5, (np.inf,)
        for width in typical * np.array([.2, .35, .6, 1, 1.7, 3]):
            a, b = np.exp(-A / (2 * width ** 2)), np.exp(-B / (2 * width ** 2))
            for power in (1e-3, 1e-2, 1e-1, 1):
                loss = 0
                for k in range(5):
                    w = solve(a[fold_a != k], b[fold_b != k], power)
                    loss += ((a[fold_a == k] @ w) ** 2).mean() / 2 - (b[fold_b == k] @ w).mean()
                best = min(best, (loss, width, power))
        _, sigma, lam = best
    kernel = lambda points: np.exp(-squared(points, centers) / (2 * sigma ** 2))  # noqa: E731
    weight = solve(kernel(base), kernel(other), lam)
    return (lambda points: kernel(points) @ weight), sigma, lam


def pearson(ratio, base, other) -> float:
    """密度比から求めた、2つの分布の違い（ピアソン・ダイバージェンス）。同じ分布なら0。"""
    return float(ratio(other).mean() - (ratio(base) ** 2).mean() / 2 - .5)


def main() -> None:
    study = Study(__doc__, "密度比推定", comparing)
    base, other, first, second = study.two(least=30)
    rng = study.rng
    P, Q, used = encode(base, other, study.notes)
    a, b = (M if len(M) <= LIMIT else M[rng.choice(len(M), LIMIT, replace=False)] for M in (P, Q))
    # 前半で当てはめ、後半で違いを測る。同じデータで測ると、違いが大きめに出るため
    a, b = rng.permutation(a), rng.permutation(b)
    ha, hb = len(a) // 2, len(b) // 2
    half, sigma, lam = fit(a[:ha], b[:hb], rng)
    gap, chance, pool = pearson(half, a[ha:], b[hb:]), [], np.vstack([a, b])
    for _ in range(40):
        mixed = rng.permutation(pool)
        u, v = mixed[:len(a)], mixed[len(a):]
        chance.append(pearson(fit(u[:ha], v[:hb], rng, sigma, lam)[0], u[ha:], v[hb:]))
    edge = max(0.0, float(np.percentile(chance, 95)))
    ratio, sigma, lam = fit(a, b, rng)
    weight, unusual = ratio(P), ratio(Q)
    effective = weight.sum() ** 2 / (weight ** 2).sum() if weight.any() else 0.0
    different = gap > edge

    for frame, value, name in ((base, weight, "weights_base.csv"), (other, unusual, "ratio_other.csv")):
        frame.assign(密度比=np.round(value, 4)).to_csv(study.out / name, index=True, index_label="元の行番号（0始まり）", encoding="utf-8-sig")
    fig, ax = study.plt.subplots(figsize=(8.5, 3.6))
    edges = np.linspace(0, max(2, np.percentile(np.concatenate([weight, unusual]), 99)), 40)
    for value, color, name in ((weight, "#9a9a9a", first), (unusual, ds.BLUE, second)):
        ax.hist(np.clip(value, 0, edges[-1]), bins=edges, weights=np.full(len(value), 1 / len(value)), histtype="stepfilled", color=color, alpha=.45, label=name)
    ax.axvline(1, color=ds.ORANGE, lw=2, ls="--", label="1倍（同じ出やすさ）")
    ax.set(xlabel=f"密度比（{second} ÷ {first}）", ylabel="割合")
    ax.legend(frameon=False)
    study.report.figure(fig, "ratio.png", "密度比の分布", f"1より大きい行は「{second}」らしい行、小さい行は「{first}」らしい行です。全体が1の近くに集まっていれば、2つはよく似ています。")
    rows = []
    for name in used:
        if pd.api.types.is_numeric_dtype(base[name]) and pd.api.types.is_numeric_dtype(other[name]):
            v = base[name].astype(float)
            ok = v.notna().to_numpy()
            total = weight[ok].sum()
            rows.append([name, s(v.mean()), s(np.average(v[ok], weights=weight[ok])) if total > 0 else "-", s(other[name].mean())])
    if rows:
        study.report.heading("重みを付けると、基準の平均は相手に近づくか", "密度比を重みにして基準の平均を取り直した値です。相手の平均に近いほど、重みがうまく働いています。")
        study.report.table(["列", f"{first} の平均", "重みを付けた平均", f"{second} の平均"], rows)
    lines = [f"違いの大きさ {gap:.3f}（同じ分布でも {edge:.3f} まで出る）",
             f"重みを付けたときの、{first} の実質的な件数: {effective:,.0f}件（元は{len(P):,}件）",
             f"{second} のうち、{first} の2倍以上出やすい行: {np.mean(unusual > 2):.0%}"]
    lines += [f"{n}: {first} {m} → 重み付き {w}（{second} {o}）" for n, m, w, o in rows[:5]]
    if different and effective < .2 * len(P):
        study.notes.append("重みが一部の行に集中しています。この重みで計算した結果は不安定です。重なりの少ない列を外すか、相手のデータを集めてください。")
    if P.shape[1] > 15:
        study.notes.append(f"変数を展開すると{P.shape[1]}列あり、密度比は粗くなります。関係のある列に絞ってください。")
    verdict = (f"「{first}」と「{second}」は、組み合わせまで含めて分布が違います。重み（密度比）を weights_base.csv に保存しました。" if different
               else f"「{first}」と「{second}」に、偶然を超える違いは見つかりませんでした。重み付けは要りません。")
    study.settings.update({"山の幅": f"{sigma:.3g}", "罰の強さ": f"{lam:g}"})
    study.finish(verdict, lines, base=first, other=second, divergence=gap, chance=edge, different=bool(different), effective=effective, columns=used)


if __name__ == "__main__":
    main()
