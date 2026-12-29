"""変換済みデータでランダムフォレストを学習し、評価と、効いた変数の確認まで行う。

例: python train.py --data prepared --out results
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
import trees  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def fit(task, X, y, count, min_leaf, share, seed):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    make = RandomForestRegressor if task == "regression" else RandomForestClassifier
    return make(count, min_samples_leaf=min_leaf, max_features=share, n_jobs=-1, random_state=seed).fit(X, y)


def predict(model, X, task):
    if task == "regression":
        return model.predict(X)
    proba = model.predict_proba(X)
    return proba[:, 1] if task == "binary" else proba


def importance(model, X, y, task, groups, seed, rounds=5) -> pd.DataFrame:
    """変数の値をでたらめに入れ替え、誤差がどれだけ増えるかを測る。"""
    metric = "rmse" if task == "regression" else "logloss"
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(X), min(len(X), 2000), replace=False)
    X, y = X[pick], y[pick]
    base, rows = ev.score(task, y, predict(model, X, task))[metric], []
    for label, columns in groups.items():
        losses = []
        for _ in range(rounds):
            broken = X.copy()
            broken[:, columns] = X[rng.permutation(len(X))][:, columns]
            losses.append(ev.score(task, y, predict(model, broken, task))[metric] / base - 1)
        rows.append({"変数": label, "誤差の増加率": np.mean(losses), "最小": np.min(losses), "最大": np.max(losses)})
    return pd.DataFrame(rows).sort_values("誤差の増加率", ascending=False)


def dependence(report, model, X, task, table, groups, names, classes, seed) -> None:
    """効いた数値の変数について、値を動かしたときの予測の平均を描く。"""
    flags = {j for columns in groups.values() for j in columns if np.isin(X[:, j], (0, 1)).all()}
    show = [groups[v][0] for v in table["変数"] if len(groups[v]) == 1 and groups[v][0] not in flags][:4]
    if not show or task == "multiclass":
        return
    base = X[np.random.default_rng(seed).choice(len(X), min(len(X), 500), replace=False)]
    fig, axes = report.plt.subplots(1, len(show), figsize=(3 * len(show) + 0.6, 3.2), sharey=True, squeeze=False)
    for ax, j in zip(axes[0], show):
        grid = np.unique(np.quantile(X[:, j], np.linspace(0.02, 0.98, 25)))
        mean = []
        for value in grid:
            moved = base.copy()
            moved[:, j] = value
            mean.append(predict(model, moved, task).mean())
        ax.plot(grid, mean, color=ds.BLUE, lw=2)
        ax.set_xlabel(names[j])
    axes[0, 0].set_ylabel("予測の平均" if task == "regression" else f"「{classes[1]}」の確率の平均")
    report.figure(fig, "dependence.png", "変数の値と予測の関係",
                  "ほかの変数はそのままで、1つの変数だけを動かしたときの予測の平均です。モデルの中での関係で、原因であることは示しません。")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="convert.py の出力フォルダ")
    p.add_argument("--out", required=True, help="結果を保存するフォルダ")
    p.add_argument("--trees", type=int, default=300, help="木の本数")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.trees < 10:
        ds.fail("--trees は10以上にしてください。")

    data, out = Path(args.data), Path(args.out)
    meta, X, y, split, row_index = ev.load_prepared(data, "random-forest")
    ev.prepare_out(data, out)
    task, classes, names = meta["task"], meta["classes"], meta["feature_names"]
    transform = json.loads((data / "transform.json").read_text(encoding="utf-8"))
    train, valid, test = (split == k for k in range(3))
    if task != "regression" and len(np.unique(y[train])) < len(classes):
        ds.fail("学習データに現れないクラスがあります。件数の少ないクラスをまとめるか、除いてください。")

    # 葉の最低件数と、質問ごとに候補にする変数の割合だけを、検証データで選ぶ
    metric, trials = "rmse" if task == "regression" else "logloss", []
    for min_leaf in (2, 5, 15):
        for share in ("sqrt", 0.4):
            model = fit(task, X[train], y[train], args.trees, min_leaf, share, args.seed)
            trials.append((ev.score(task, y[valid], predict(model, X[valid], task))[metric], min_leaf, share, model))
    valid_loss, min_leaf, share, model = min(trials, key=lambda t: t[0])

    pred = predict(model, X[test], task)
    last_path = data / "baseline_last.npy"
    last = np.load(last_path)[test] if last_path.exists() else None
    result = ev.evaluate(task, y[test], pred, y[train], last, args.seed)
    notes = result["notes"]
    if task == "regression":
        notes += trees.range_note(y[train], y[test])
    groups = trees.group_columns(names, transform)
    table = importance(model, X[test], y[test], task, groups, args.seed)
    single = [groups[v][0] for v in table["変数"].head(30) if len(groups[v]) == 1 and X[train][:, groups[v][0]].std() > 1e-9]
    if len(single) > 1:
        corr = np.abs(np.corrcoef(X[train][:, single], rowvar=False))
        pairs = [f"{names[single[a]]}と{names[single[b]]}" for a, b in zip(*np.where(np.triu(corr, 1) > 0.9))]
        if pairs:
            notes.append(f"ほぼ同じ動きをする変数があります: {'、'.join(pairs[:3])}。"
                         "片方を入れ替えてももう片方で補えるため、重要度は実際より低く出ます。")

    table.to_csv(out / "feature_importance.csv", index=False, encoding="utf-8-sig")
    ev.prediction_frame(task, classes, pred, row_index[test], y[test]).to_csv(
        out / "test_predictions.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(out / "model.npz", **trees.pack(model.estimators_, task != "regression"))
    shutil.copyfile(data / "transform.json", out / "transform.json")
    result.update(trees=args.trees, min_leaf=min_leaf, max_features=share, valid_loss=valid_loss,
                  rows={"train": int(train.sum()), "valid": int(valid.sum()), "test": int(test.sum())})
    (out / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    ev.print_result(result)
    print(f"設定: 木{args.trees}本 / 葉の最低件数 {min_leaf} / 検証誤差 {valid_loss:.4g}")
    useful = table[table["最小"] > 0].head(6)
    print("効いた変数（値を入れ替えたときの誤差の増加）:",
          "、".join(f"{r['変数']} +{r['誤差の増加率']:.1%}" for _, r in useful.iterrows()) or "はっきり効いた変数はなし")
    for note in notes:
        print("注意:", note)

    report = ev.Report(out, "ランダムフォレスト 解析結果", meta)
    report.accuracy(result)
    top = table.head(15).iloc[::-1]
    fig, ax = report.plt.subplots(figsize=(8, 0.38 * len(top) + 1.2))
    ax.barh(range(len(top)), top["誤差の増加率"] * 100, height=0.6, color=ds.BLUE)
    ax.hlines(range(len(top)), top["最小"] * 100, top["最大"] * 100, color=ds.INK, lw=1.2)
    ax.set_yticks(range(len(top)), top["変数"])
    ax.set_xlabel("誤差の増加率（%）")
    ax.grid(axis="y", visible=False)
    report.figure(fig, "importance.png", "効いた変数",
                  "テストデータでその変数の値だけをでたらめに入れ替え、誤差が増えた割合です。長いほど、予測がその変数に頼っています。"
                  "細い線は5回入れ替えたときの幅で、0をまたぐ変数は効いたと言えません。")
    dependence(report, model, X[train], task, table, groups, names, classes, args.seed)
    report.prediction(task, y[test], pred, classes)
    report.write(result["verdict"], notes, {"木の本数": args.trees, "葉の最低件数": min_leaf,
                                            "質問ごとに候補にする変数": "変数の数の平方根" if share == "sqrt" else f"全体の{share:.0%}"})


if __name__ == "__main__":
    main()
