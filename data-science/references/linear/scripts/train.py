"""変換済みデータで線形回帰・ロジスティック回帰を学習し、評価と係数の解釈まで行う。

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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PENALTIES = [0.01, 0.1, 1, 10, 100, 1000]  # 大きいほど係数を0に近づける


def fit(task, X, y, penalty):
    """係数 (出力数, 特徴量数) と切片 (出力数,) を返す。"""
    from sklearn.linear_model import LogisticRegression, Ridge

    if task == "regression":
        model = Ridge(alpha=penalty).fit(X, y)
    else:
        # scikit-learn 1.10で正則化の指定が C から alpha（= 1/C）に変わった
        new = "alpha" in LogisticRegression().get_params()
        model = LogisticRegression(**({"alpha": penalty} if new else {"C": 1 / penalty}), max_iter=2000).fit(X, y)
    return np.atleast_2d(model.coef_), np.atleast_1d(model.intercept_)


def predict(task, coef, intercept, X):
    z = X @ coef.T + intercept
    if task == "regression":
        return z[:, 0]
    if task == "binary":
        return 1 / (1 + np.exp(-np.clip(z[:, 0], -500, 500)))
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def coefficient_table(task, names, classes, coef, draws, stats, numeric) -> pd.DataFrame:
    """係数と95%区間。数値の変数は、元の単位で1増えたときの値も示す。"""
    low, high = np.percentile(draws, [2.5, 97.5], axis=0) if len(draws) else (coef * np.nan, coef * np.nan)
    rows = []
    for k in range(len(coef)):
        for j, name in enumerate(names):
            row = {"変数": name, "係数": coef[k, j], "下限": low[k, j], "上限": high[k, j],
                   "元の単位で1増えたとき": coef[k, j] / stats[name]["std"] if name in numeric else coef[k, j]}
            if task == "multiclass":
                row = {"クラス": classes[k], **row}
            rows.append(row)
    table = pd.DataFrame(rows)
    return table.iloc[np.argsort(-table["係数"].abs().to_numpy(), kind="stable")]


def diagnose(X, residual, names, numeric) -> list[str]:
    """直線では表せない関係と、互いに似すぎた変数を探す。"""
    notes, curved = [], []
    index = [names.index(n) for n in names if n in numeric and X[:, names.index(n)].std() > 1e-9]
    for j in index:
        x = X[:, j]
        design = np.column_stack([np.ones(len(x)), x])
        square = x ** 2 - design @ np.linalg.lstsq(design, x ** 2, rcond=None)[0]
        if square.std() > 1e-9 and residual.std() > 1e-12 and abs(np.corrcoef(square, residual)[0, 1]) > 0.2:
            curved.append(names[j])
    if curved:
        notes.append(f"直線では表しきれない関係が疑われます: {'、'.join(curved[:5])}。lightgbm との比較を勧めます。")
    if 1 < len(index) <= 500:
        corr = np.corrcoef(X[:, index], rowvar=False)
        pairs = [f"{names[index[a]]}と{names[index[b]]}" for a, b in zip(*np.where(np.triu(np.abs(corr), 1) > 0.9))]
        if pairs:
            notes.append(f"ほぼ同じ動きをする変数があり、係数を分け合っています: {'、'.join(pairs[:5])}。"
                         "個々の係数は解釈せず、片方を外すことを検討してください。")
    return notes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="convert.py の出力フォルダ")
    p.add_argument("--out", required=True, help="結果を保存するフォルダ")
    p.add_argument("--penalty", type=float, help="正則化の強さ。省略すると検証データで選ぶ")
    p.add_argument("--bootstrap", type=int, default=100, help="係数の区間を求めるための再学習の回数")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.penalty is not None and args.penalty <= 0:
        ds.fail("--penalty は0より大きい値にしてください。")

    data, out = Path(args.data), Path(args.out)
    meta, X, y, split, row_index = ev.load_prepared(data, "linear")
    ev.prepare_out(data, out)
    task, classes, names = meta["task"], meta["classes"], meta["feature_names"]
    train, valid, test = (split == k for k in range(3))
    if task != "regression" and len(np.unique(y[train])) < len(classes):
        ds.fail("学習データに現れないクラスがあります。件数の少ないクラスをまとめるか、除いてください。")

    # 正則化の強さは検証データで選ぶ
    trials = []
    for penalty in [args.penalty] if args.penalty else PENALTIES:
        coef, intercept = fit(task, X[train], y[train], penalty)
        measured = ev.score(task, y[valid], predict(task, coef, intercept, X[valid]))
        trials.append((measured["rmse" if task == "regression" else "logloss"], penalty, coef, intercept))
    valid_loss, penalty, coef, intercept = min(trials, key=lambda t: t[0])

    pred = predict(task, coef, intercept, X[test])
    last_path = data / "baseline_last.npy"
    last = np.load(last_path)[test] if last_path.exists() else None
    result = ev.evaluate(task, y[test], pred, y[train], last, args.seed)

    # 学習データを引き直して係数のばらつきを見る
    rng, draws, pool = np.random.default_rng(args.seed), [], np.flatnonzero(train)
    for _ in range(args.bootstrap):
        pick = rng.choice(pool, len(pool))
        if task == "regression" or len(np.unique(y[pick])) == len(classes):
            draws.append(fit(task, X[pick], y[pick], penalty)[0])
    transform = json.loads((data / "transform.json").read_text(encoding="utf-8"))
    flags = {f"{c['name']}={v}" for c in transform["columns"] if c["kind"] == "category" for v in c["categories"]}
    base_name = lambda n: n.split("（")[0] if meta["window"] else n  # noqa: E731  窓で切り出した列は元の列の値で戻す
    numeric = {n for n in names if base_name(n) not in flags}
    stats = {n: transform["stats"][base_name(n)] for n in numeric}
    table = coefficient_table(task, names, classes, coef, np.array(draws), stats, numeric)

    residual = y[train] - predict(task, coef, intercept, X[train]) if task != "multiclass" else np.zeros(int(train.sum()))
    notes = result["notes"] = result["notes"] + diagnose(X[train], residual, names, numeric)
    if train.sum() < 10 * len(names):
        notes.append(f"特徴量{len(names)}個に対して学習データが{int(train.sum())}件と少なく、係数が不安定になりやすい状態です。")

    table.to_csv(out / "coefficients.csv", index=False, encoding="utf-8-sig")
    ev.prediction_frame(task, classes, pred, row_index[test], y[test]).to_csv(
        out / "test_predictions.csv", index=False, encoding="utf-8-sig")
    (out / "model.json").write_text(json.dumps({"coef": coef.tolist(), "intercept": intercept.tolist()}), encoding="utf-8")
    shutil.copyfile(data / "transform.json", out / "transform.json")
    result.update(penalty=penalty, valid_loss=valid_loss,
                  rows={"train": int(train.sum()), "valid": int(valid.sum()), "test": int(test.sum())})
    (out / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    ev.print_result(result)
    print(f"正則化の強さ: {penalty:g} / 検証誤差 {valid_loss:.4g}")
    unit = {"regression": "目的変数の増減", "binary": f"「{(classes or ['', ''])[-1]}」の対数オッズの増減",
            "multiclass": "各クラスの選ばれやすさの増減"}[task]
    print(f"係数の大きい変数（数値は1標準偏差、0/1の列は該当時の{unit}）:")
    for _, row in table.head(8).iterrows():
        unsure = "" if row["下限"] * row["上限"] > 0 else "（区間が0をまたぐ）"
        label = f"[{row['クラス']}] " if task == "multiclass" else ""
        print(f"  {label}{row['変数']}: {row['係数']:+.3g}（{row['下限']:+.3g}〜{row['上限']:+.3g}）{unsure}")
    for note in notes:
        print("注意:", note)

    report = ev.Report(out, "線形モデル 解析結果", meta)
    report.accuracy(result)
    top = table.head(15).iloc[::-1]
    labels = [f"{r['変数']}［{r['クラス']}］" if task == "multiclass" else r["変数"] for _, r in top.iterrows()]
    fig, ax = report.plt.subplots(figsize=(8, 0.38 * len(top) + 1.2))
    spots = np.arange(len(top))
    ax.hlines(spots, top["下限"], top["上限"], color="#9dc8f7", lw=5)
    ax.scatter(top["係数"], spots, color=ds.BLUE, s=50, zorder=3)
    ax.axvline(0, color=ds.SUB, lw=1)
    ax.set_yticks(spots, labels)
    ax.set_xlabel(f"係数（{unit}）")
    report.figure(fig, "coefficients.png", "係数と95%区間",
                  "点が係数、帯が95%区間です。右ほど値を上げ、左ほど下げます。帯が0の線をまたぐ変数は、向きがはっきりしません。"
                  "数値の変数は1標準偏差あたり、0/1の列は該当したときの値です。係数は関連の強さで、原因であることは示しません。")
    report.heading("元の単位で見た係数", "数値の変数が1増えたときの変化です（他の変数が同じ場合）。")
    report.table(["変数", *(["クラス"] if task == "multiclass" else []), "1増えたときの変化"],
                 [[r["変数"], *([r["クラス"]] if task == "multiclass" else []), f"{r['元の単位で1増えたとき']:+.4g}"]
                  for _, r in table.head(20).iterrows()])
    report.prediction(task, y[test], pred, classes)
    report.write(result["verdict"], notes, {"正則化の強さ": penalty, "係数の再学習": f"{len(draws)}回"})


if __name__ == "__main__":
    main()
