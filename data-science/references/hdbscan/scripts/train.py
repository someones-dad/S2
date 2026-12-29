"""変換済みデータを、点の密集している場所ごとにグループ分けし、外れ値も見つける。

例: python train.py --data prepared --out results
    python train.py --data prepared --out results --min-size 50
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
import evaluation as ev  # noqa: E402
import trees  # noqa: E402
from groups import Profile  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SHARES = (0.01, 0.02, 0.05, 0.1)  # 最小のグループを、全体の何割とみなすかの候補
FIT_LIMIT, CHECK_LIMIT = 10000, 1000  # 距離の計算は件数の2乗で重くなるため、多いときは抜き出す


def neighbors_for(size: int) -> int:
    return max(3, min(size // 2, 15))


def fit(X, size):
    from sklearn.cluster import HDBSCAN
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return HDBSCAN(min_cluster_size=size, min_samples=neighbors_for(size), copy=True).fit(X).labels_


def separation(X, labels, k) -> float:
    """グループ間のすき間が、グループ内のつながりの何倍か（まとまりに入った件数の割合を掛ける）。"""
    from scipy.sparse.csgraph import minimum_spanning_tree
    from scipy.spatial.distance import cdist

    ids = np.unique(labels[labels >= 0])
    if len(ids) < 2:
        return 0.0
    distance = cdist(X, X)
    core = np.partition(distance, min(k, len(X) - 1), axis=1)[:, min(k, len(X) - 1)]
    reach = np.maximum(distance, np.maximum(core[:, None], core[None]))
    total = 0.0
    for c in ids:
        own, other = labels == c, (labels >= 0) & (labels != c)
        # 最大値は端の1点に左右されるため、長いほうから1割のところの長さを使う
        inside = np.quantile(minimum_spanning_tree(reach[np.ix_(own, own)] + 1e-12).data, 0.9)
        total += own.sum() * reach[np.ix_(own, other)].min() / max(inside, 1e-9)
    return total / len(X)


def best_share(X, shares):
    """(まとまりの強さ, 割合) が最もよいものを返す。"""
    found = []
    for share in shares:
        size = max(5, round(share * len(X)))
        found.append((separation(X, fit(X, size), neighbors_for(size)), share))
    return max(found, key=lambda t: t[0])


def shapeless(X, rng):
    """広がり・ゆがみ・相関は同じで、密集した場所のないデータを作る。種類の少ない列は並べ替えるだけにする。"""
    discrete = np.array([len(np.unique(X[:, j])) <= 20 for j in range(X.shape[1])])
    fake = np.empty_like(X)
    for j in np.flatnonzero(discrete):
        fake[:, j] = rng.permutation(X[:, j])
    smooth = np.flatnonzero(~discrete)
    if len(smooth):
        # 金額のように片側へ裾を引く列は、ゆがみをならしてから作り、元のゆがみに戻す
        from sklearn.preprocessing import PowerTransformer
        shape = PowerTransformer().fit(X[:, smooth])
        flat = shape.transform(X[:, smooth])
        drawn = rng.multivariate_normal(np.zeros(len(smooth)), np.atleast_2d(np.cov(flat, rowvar=False)), len(X), method="eigh")
        made = shape.inverse_transform(np.clip(drawn, flat.min(axis=0), flat.max(axis=0)))
        fake[:, smooth] = np.where(np.isfinite(made), made, X[:, smooth].mean(axis=0))
    return fake


def assign(X, model):
    """最も近い点と同じグループに入れる。そのグループの点どうしの間隔より遠ければ外れ値（-1）。"""
    from sklearn.neighbors import NearestNeighbors
    distance, index = NearestNeighbors(n_neighbors=1).fit(model["points"]).kneighbors(X)
    labels = model["labels"][index[:, 0]]
    return np.where(distance[:, 0] <= model["limits"][labels], labels, -1), distance[:, 0]


def splitting_columns(X, labels, groups) -> list[str]:
    """値の種類が少なく、どのグループの中でもほぼ1種類の値しかない列（その値で機械的に分かれた疑いがある）。"""
    found = []
    for label, columns in groups.items():
        code = np.unique(X[:, columns], axis=0, return_inverse=True)[1].ravel()
        if code.max() + 1 > 20:
            continue
        top = lambda member: np.bincount(code[member]).max()  # noqa: E731
        inside = sum(top(labels == c) for c in range(labels.max() + 1)) / max((labels >= 0).sum(), 1)
        if inside > 0.95 and top(labels >= 0) / (labels >= 0).sum() < 0.9:
            found.append(label)
    return found


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="convert.py の出力フォルダ")
    p.add_argument("--out", required=True, help="結果を保存するフォルダ")
    p.add_argument("--min-size", type=int, help="何件以上のまとまりをグループとみなすか。省略すると自動で選ぶ")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    data, out = Path(args.data), Path(args.out)
    meta, X, _, _, row_index = ev.load_prepared(data, "hdbscan")
    ev.prepare_out(data, out)
    names, rng = meta["feature_names"], np.random.default_rng(args.seed)
    if args.min_size is not None and not 5 <= args.min_size <= len(X) // 2:
        ds.fail(f"--min-size は5以上、件数の半分（{len(X) // 2}）以下にしてください。")

    # 最小の件数を選び、密集した場所のないデータと比べて、偶然でないかを見る
    check = X[rng.choice(len(X), min(CHECK_LIMIT, len(X)), replace=False)]
    shares = (args.min_size / len(X),) if args.min_size else SHARES
    strength, share = best_share(check, shares)
    rounds = 19  # 19回とも上回れば、偶然の可能性は5%以下
    null = [best_share(shapeless(check, rng), shares)[0] for _ in range(rounds)]
    beaten = int(sum(strength > v for v in null))

    size = args.min_size or max(5, round(share * len(X)))
    used = np.arange(len(X)) if len(X) <= FIT_LIMIT else np.sort(rng.choice(len(X), FIT_LIMIT, replace=False))
    part_size = max(5, round(size * len(used) / len(X)))
    raw = fit(X[used], part_size)
    count = int(raw.max()) + 1
    notes = []
    if count < 1:
        verdict = "密集したグループは見つかりませんでした。全体が1つのまとまりか、まばらに広がっています。"
        labels, distance = np.full(len(X), -1), np.full(len(X), np.nan)
    else:
        from sklearn.neighbors import NearestNeighbors
        order = np.argsort(-np.bincount(raw[raw >= 0]))  # 件数の多い順に番号を付け直す
        raw = np.where(raw >= 0, np.argsort(order)[raw], -1)
        points, member = X[used][raw >= 0], raw[raw >= 0]
        limits = []
        for c in range(count):
            own = points[member == c]
            near = min(neighbors_for(part_size), len(own) - 1)
            limits.append(np.quantile(NearestNeighbors(n_neighbors=near + 1).fit(own).kneighbors(own)[0][:, -1], 0.95))
        model = {"points": points, "labels": member, "limits": np.array(limits)}
        labels, distance = assign(X, model)
        labels[used] = raw
        np.savez_compressed(out / "model.npz", **model)
        found = "はっきり" if beaten == rounds else ""
        verdict = f"密集したグループが{count}つ{found}見つかりました。" + (
            "密集のないデータでは現れない強さです。" if beaten == rounds else
            f"ただし、密集のないデータでも同程度のまとまりが{rounds}回中{rounds - beaten}回現れたため、偶然の可能性が残ります。")
    transform = json.loads((data / "transform.json").read_text(encoding="utf-8"))
    split_by = splitting_columns(X, labels, trees.group_columns(names, transform)) if count >= 1 else []
    if split_by:
        listed = "・".join(split_by[:5])
        verdict = f"{count}つに分かれましたが、「{listed}」の値ごとに分かれています。値の種類が少ない列では機械的にこうなるため、新しい発見とは言えません。"
        notes.append(f"「{listed}」を --drop で外して変換し直し、それでもグループが残るかを確かめてください。")
    outliers = int((labels < 0).sum())
    if count >= 1 and outliers > 0.3 * len(X):
        notes.append(f"{outliers / len(X):.0%}がどのグループにも入りませんでした。全員を分けたいなら kmeans を使ってください。")
    if X.shape[1] > 15:
        notes.append(f"変数が{X.shape[1]}個あり、密集を見分けにくい状態です。列を絞るか、先に pca で要約してください。")
    if count > 12:
        notes.append("グループが多すぎます。--min-size を大きくすると、まとまりが減ります。")

    frame = pd.DataFrame({"元データの行番号（0始まり）": row_index, "グループ": np.where(labels < 0, "外れ値", (labels + 1).astype(str))})
    frame.sort_values("元データの行番号（0始まり）").to_csv(out / "clusters.csv", index=False, encoding="utf-8-sig")
    shutil.copyfile(data / "transform.json", out / "transform.json")
    (out / "metrics.json").write_text(json.dumps(
        {"verdict": verdict, "groups": count, "outliers": outliers, "min_size": size, "separation": strength,
         "separation_null": null, "notes": notes}, ensure_ascii=False, indent=1), encoding="utf-8")

    print("判定:", verdict)
    print(f"まとまりの強さ {strength:.2f} / 密集のないデータでは最大 {max(null):.2f} / 最小の件数 {size}")
    report = ev.Report(out, "HDBSCAN 解析結果", meta)
    if count >= 1:
        profile = Profile(X, labels, names, data)
        profile.table.to_csv(out / "profile.csv", index=False, encoding="utf-8-sig")
        profile.show()
        print(f"  外れ値: {outliers}件（{outliers / len(X):.0%}）")
        report.heading("件数")
        report.table(["グループ", "件数", "割合"], [[f"グループ{c + 1}", n, f"{n / len(X):.1%}"] for c, n in enumerate(profile.sizes)]
                     + [["外れ値", outliers, f"{outliers / len(X):.1%}"]])
        profile.figures(report, args.seed)
    for note in notes:
        print("注意:", note)
    report.heading("偶然ではないかの確認", f"まとまりの強さは{strength:.2f}でした。広がり・ゆがみ・相関は同じで、密集した場所のないデータを{rounds}回作ると、"
                   f"強さは最大{max(null):.2f}で、{beaten}回は今回を下回りました。")
    report.write(verdict, notes, {"グループとみなす最小の件数": size, "決め方": "指定" if args.min_size else "まとまりの強さが最大",
                                  "密度を測る近くの点の数": neighbors_for(part_size), "計算に使った件数": len(used)})


if __name__ == "__main__":
    main()
