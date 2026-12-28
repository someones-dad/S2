"""変換済みデータをk-meansでグループに分け、各グループの特徴をまとめる。

例: python train.py --data prepared --out results
    python train.py --data prepared --out results --k 4
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
import evaluation as ev  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SAMPLE = 3000  # シルエット係数は件数の2乗で重くなるため、抜き出して計算する


def fit(X, k, seed, tries=10):
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=k, n_init=tries, random_state=seed).fit(X)


def silhouette(X, labels, seed) -> float:
    from sklearn.metrics import silhouette_score
    if len(np.unique(labels)) < 2:
        return -1.0
    return float(silhouette_score(X, labels, sample_size=min(SAMPLE, len(X)), random_state=seed))


def stability(X, centers, k, seed, rounds=10) -> float:
    """データを引き直して分け直し、同じ分け方になる度合い（1が完全一致、0が偶然並み）。"""
    from sklearn.metrics import adjusted_rand_score
    from sklearn.metrics.pairwise import pairwise_distances_argmin

    rng, base, results = np.random.default_rng(seed), pairwise_distances_argmin(X, centers), []
    for i in range(rounds):
        again = fit(X[rng.choice(len(X), len(X))], k, seed + i, 3)
        results.append(adjusted_rand_score(base, again.predict(X)))
    return float(np.mean(results))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="convert.py の出力フォルダ")
    p.add_argument("--out", required=True, help="結果を保存するフォルダ")
    p.add_argument("--k", type=int, help="グループの数。省略すると2〜--max-kから選ぶ")
    p.add_argument("--max-k", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    data, out = Path(args.data), Path(args.out)
    meta, X, _, _, row_index = ev.load_prepared(data, "kmeans")
    ev.prepare_out(data, out)
    names, distinct = meta["feature_names"], len(np.unique(X, axis=0))
    limit = min(args.max_k, distinct - 1)
    if limit < 2 or (args.k is not None and not 2 <= args.k < distinct):
        ds.fail(f"グループの数は2以上、異なるデータの数（{distinct}）未満にしてください。")

    candidates = sorted({*range(2, limit + 1), *([args.k] if args.k else [])})
    models = {k: fit(X, k, args.seed) for k in candidates}
    quality = {k: silhouette(X, m.labels_, args.seed) for k, m in models.items()}
    k = args.k or max(quality, key=quality.get)

    # 件数の多い順に番号を付け直す
    order = np.argsort(-np.bincount(models[k].labels_, minlength=k))
    centers = models[k].cluster_centers_[order]
    labels = np.argsort(order)[models[k].labels_]
    sizes = np.bincount(labels, minlength=k)

    # 変数どうしのつながりを壊したデータと比べ、群れの構造があるかを見る
    rng = np.random.default_rng(args.seed)
    broken = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
    null = silhouette(broken, fit(broken, k, args.seed, 3).labels_, args.seed)
    stable = stability(X, centers, k, args.seed)
    if quality[k] < null + 0.05:
        verdict = "はっきりしたグループは見つかりませんでした。関連のないデータを分けた場合と同程度で、便宜的な区分にとどまります。"
    elif stable < 0.7:
        verdict = f"{k}グループに分けましたが、データを少し変えると分け方が変わります。区分を固定的なものとして扱わないでください。"
    else:
        verdict = f"{k}つのグループに分かれ、データを引き直してもほぼ同じ分け方になります。"
        if quality[k] < 0.25:
            verdict += "ただし、まとまりは弱く、グループの境目はあいまいです。"
    notes = []
    if sizes.min() < max(5, 0.01 * len(X)):
        notes.append(f"最小のグループは{sizes.min()}件です。外れ値だけを拾っている可能性があります。")
    near = [str(c) for c, q in quality.items() if c != k and q > quality[k] - 0.02]
    if near and not args.k:
        notes.append(f"{'、'.join(near)}グループでも、まとまりはほぼ同じです。使い道に合う数を選んでください。")

    # 各グループの特徴（元の単位の平均。0/1の列は割合）
    stats = json.loads((data / "transform.json").read_text(encoding="utf-8"))["stats"]
    flag = np.array([bool(np.isin(X[:, j], (0, 1)).all()) for j in range(len(names))])
    original = np.column_stack([X[:, j] if flag[j] else X[:, j] * stats[n]["std"] + stats[n]["mean"]
                                for j, n in enumerate(names)])
    profile = pd.DataFrame({"変数": names, "全体": original.mean(axis=0),
                            **{f"グループ{c + 1}": original[labels == c].mean(axis=0) for c in range(k)}})
    spread = np.where(X.std(axis=0) > 1e-9, X.std(axis=0), 1)
    gap = np.array([(X[labels == c].mean(axis=0) - X.mean(axis=0)) / spread for c in range(k)])

    distance = np.linalg.norm(X - centers[labels], axis=1)
    pd.DataFrame({"元データの行番号（0始まり）": row_index, "グループ": labels + 1, "中心からの距離": distance}).sort_values(
        "元データの行番号（0始まり）").to_csv(out / "clusters.csv", index=False, encoding="utf-8-sig")
    profile.to_csv(out / "profile.csv", index=False, encoding="utf-8-sig")
    (out / "model.json").write_text(json.dumps({"centers": centers.tolist()}), encoding="utf-8")
    shutil.copyfile(data / "transform.json", out / "transform.json")
    (out / "metrics.json").write_text(json.dumps(
        {"verdict": verdict, "k": k, "silhouette": quality, "silhouette_null": null, "stability": stable,
         "sizes": sizes.tolist(), "notes": notes}, ensure_ascii=False, indent=1), encoding="utf-8")

    print("判定:", verdict)
    print(f"まとまり（シルエット係数）{quality[k]:.3f} / 関連のないデータでは {null:.3f} / 分け方の安定度 {stable:.2f}（1が最良）")
    print("グループ数ごとのまとまり:", "、".join(f"{c}={q:.3f}" for c, q in quality.items()))
    for c in range(k):
        top = np.argsort(-np.abs(gap[c]))[:4]
        features = "、".join(f"{names[j]} {ds.short(profile.iloc[j, c + 2])}（全体{ds.short(profile['全体'][j])}）" for j in top)
        print(f"  グループ{c + 1}: {sizes[c]}件（{sizes[c] / len(X):.0%}） {features}")
    for note in notes:
        print("注意:", note)

    report = ev.Report(out, "k-means 解析結果", meta)
    from matplotlib.colors import LinearSegmentedColormap
    from sklearn.decomposition import PCA
    show = np.argsort(-np.abs(gap).max(axis=0))[:20]
    fig, ax = report.plt.subplots(figsize=(min(10, 3.5 + 1.1 * k), 0.42 * len(show) + 1.4))
    ax.imshow(gap[:, show].T, cmap=LinearSegmentedColormap.from_list("d", [ds.BLUE, "#efefef", ds.ORANGE]),
              vmin=-2, vmax=2, aspect="auto")
    for i, j in enumerate(show):
        for c in range(k):
            ax.text(c, i, ds.short(profile.iloc[j, c + 2]), ha="center", va="center", fontsize=9)
    ax.set_xticks(range(k), [f"グループ{c + 1}\n{sizes[c]}件" for c in range(k)])
    ax.set_yticks(range(len(show)), [names[j] for j in show])
    ax.grid(False)
    report.figure(fig, "profile.png", "各グループの特徴",
                  "数字は平均（0/1の列は割合）です。オレンジは全体より高く、青は低いことを表します。色の濃い変数が、そのグループの特徴です。")
    if X.shape[1] >= 2:
        flat = PCA(2, random_state=args.seed).fit(X)
        xy, columns = flat.transform(X), min(k, 3)
        rows = -(-k // columns)
        fig, axes = report.plt.subplots(rows, columns, figsize=(8, 8 / columns * rows), squeeze=False, sharex=True, sharey=True)
        for c, ax in enumerate(axes.flat):
            ax.set(xticks=[], yticks=[])
            if c >= k:
                ax.axis("off")
                continue
            ax.scatter(*xy.T, s=5, color="#d9d9d9", lw=0)
            ax.scatter(*xy[labels == c].T, s=7, color=ds.BLUE, lw=0)
            ax.set_title(f"グループ{c + 1}", fontsize=11)
        report.figure(fig, "map.png", "グループの位置",
                      f"全変数を2つの軸に縮めた図です（元の情報の{flat.explained_variance_ratio_.sum():.0%}）。"
                      "縮める際に失われた情報があるため、図の上で重なっていても、実際には離れていることがあります。")
    fig, ax = report.plt.subplots(figsize=(8, 3.4))
    ax.plot(list(quality), list(quality.values()), color=ds.BLUE, lw=2, marker="o")
    ax.axhline(null, color=ds.SUB, lw=1, ls="--")
    ax.annotate("関連のないデータの場合", (candidates[-1], null), xytext=(0, 5), textcoords="offset points", ha="right", color=ds.SUB)
    ax.scatter([k], [quality[k]], s=160, facecolor="none", edgecolor=ds.INK, lw=2, zorder=5)
    ax.set_xticks(candidates)
    ax.set(xlabel="グループの数", ylabel="シルエット係数")
    report.figure(fig, "silhouette.png", "グループの数の選び方", "高いほど、グループ内がまとまり、グループ間が離れています。丸が採用した数です。")
    report.write(verdict, notes, {"グループの数": k, "数の決め方": "指定" if args.k else "シルエット係数が最大"})


if __name__ == "__main__":
    main()
