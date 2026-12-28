"""変換済みデータでLightGBMを学習し、評価・解釈・レポート作成まで行う。

例: python train.py --data prepared --out results
    python train.py --data prepared --out results --tune 30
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

def default_params(task: str, classes, n_train: int, seed: int) -> dict:
    params = {"learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 20, "feature_fraction": 0.9,
              "bagging_fraction": 0.9, "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1,
              "seed": seed, "deterministic": True, "force_row_wise": True}
    if n_train < 1000:  # 件数が少ないときは木を小さくし、覚え込みを防ぐ
        params.update(num_leaves=15, min_data_in_leaf=10)
    params.update({"regression": {"objective": "regression", "metric": "rmse"},
                   "binary": {"objective": "binary", "metric": "binary_logloss"},
                   "multiclass": {"objective": "multiclass", "metric": "multi_logloss",
                                  "num_class": len(classes or [])}}[task])
    return params


def random_params(rng) -> dict:
    return {"learning_rate": float(10 ** rng.uniform(-2, -0.8)), "num_leaves": int(2 ** rng.uniform(2.5, 7)),
            "min_data_in_leaf": int(10 ** rng.uniform(0.7, 2.1)), "feature_fraction": float(rng.uniform(0.5, 1)),
            "bagging_fraction": float(rng.uniform(0.6, 1)), "lambda_l2": float(10 ** rng.uniform(-3, 1.5))}


def explain(model, X, names, best_iteration, limit=5000, seed=0):
    """SHAP値（予測を変数ごとの貢献に分けた値）を、LightGBM内蔵の計算で求める。"""
    import numpy as np
    import pandas as pd

    pick = np.arange(len(X))
    if len(X) > limit:
        pick = np.sort(np.random.default_rng(seed).choice(len(X), limit, replace=False))
    contribution = np.asarray(model.predict(X[pick], num_iteration=best_iteration, pred_contrib=True))
    width = len(names) + 1  # 最後の1列は全体の基準値
    contribution = contribution.reshape(len(pick), -1, width)[:, :, :-1]
    table = pd.DataFrame({
        "変数": names,
        "平均絶対SHAP": np.abs(contribution).mean(axis=(0, 1)),
        "gain": model.feature_importance("gain", iteration=best_iteration),
        "分岐に使われた回数": model.feature_importance("split", iteration=best_iteration),
    })
    return table.sort_values("平均絶対SHAP", ascending=False), contribution, pick


def make_figures(report, history, best_iteration, table, contribution, X_shap, names, categorical) -> None:
    import numpy as np
    plt, save = report.plt, report.figure

    metric = next(iter(history["学習"]))
    fig, ax = plt.subplots(figsize=(8, 4))
    for (name, values), color in zip(history.items(), (ds.BLUE, ds.ORANGE)):
        ax.plot(np.arange(1, len(values[metric]) + 1), values[metric], color=color, lw=2, label=name)
    ax.axvline(best_iteration, color=ds.SUB, lw=1, ls="--")
    ax.annotate(f"採用 {best_iteration}本", (best_iteration, ax.get_ylim()[1]), xytext=(5, -12),
                textcoords="offset points", color=ds.SUB)
    ax.set(xlabel="木の本数", ylabel=metric)
    ax.legend(frameon=False)
    save(fig, "learning_curve.png", "学習の進み方",
         "検証の誤差が最小になった本数を採用しています。学習と検証の差が大きく開くほど、覚え込み（過学習）が強い状態です。")

    top = table.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(top) + 1.2))
    ax.barh(top["変数"], top["平均絶対SHAP"], color=ds.BLUE, height=0.65)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("平均絶対SHAP（予測を動かした大きさ）")
    save(fig, "importance.png", "予測に効いた変数",
         "棒が長いほど、予測を大きく動かした変数です。モデルが使った度合いであり、原因であることは示しません。")

    if contribution.shape[1] == 1:
        numeric = [n for n in table["変数"] if n not in categorical and table.set_index("変数").at[n, "平均絶対SHAP"] > 0][:4]
        if numeric:
            shape = (1, len(numeric)) if len(numeric) < 3 else (2, 2)
            fig, axes = plt.subplots(*shape, figsize=(8, 3.4 * shape[0]), squeeze=False)
            for ax in axes.flat[len(numeric):]:
                ax.axis("off")
            for ax, name in zip(axes.flat, numeric):
                j = names.index(name)
                ax.scatter(X_shap[:, j], contribution[:, 0, j], s=9, alpha=0.4, color=ds.BLUE, lw=0)
                ax.axhline(0, color=ds.SUB, lw=1)
                ax.set_xlabel(name)
            for row in axes:
                row[0].set_ylabel("予測への貢献（SHAP）")
            fig.tight_layout()
            save(fig, "dependence.png", "変数の値と予測の関係",
                 "横軸が変数の値、縦軸が予測を押し上げた（＋）・押し下げた（−）量です。分類では確率に直す前の値で表します。")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="convert.py の出力フォルダ")
    p.add_argument("--out", required=True, help="結果を保存するフォルダ")
    p.add_argument("--tune", type=int, default=0, metavar="N", help="設定をN通り試し、検証データで最良のものを選ぶ")
    p.add_argument("--params", default="{}", help='LightGBMの設定をJSONで上書き（例: \'{"num_leaves": 63}\'）')
    p.add_argument("--rounds", type=int, default=5000, help="木の本数の上限")
    p.add_argument("--patience", type=int, default=100, help="検証誤差が改善しないとき、何本待って止めるか")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    lgb = ds.import_lightgbm()  # 起動し直すことがあるため、必ず最初に呼ぶ
    import numpy as np
    import pandas as pd

    data, out = Path(args.data), Path(args.out)
    meta, X, y, split, row_index = ev.load_prepared(data, "lightgbm")
    ev.prepare_out(data, out)
    task, classes, names = meta["task"], meta["classes"], meta["feature_names"]
    part = {name: split == k for k, name in enumerate(("train", "valid", "test"))}
    categorical = [names.index(c) for c in meta["categorical_features"]]
    try:
        override = json.loads(args.params)
    except json.JSONDecodeError as error:
        ds.fail(f"--params はJSON形式で指定してください: {error}")

    def fit(params):
        # 変数名はLightGBMに渡さない（日本語や記号を含む名前で失敗することがあるため、番号で対応づける）
        train = lgb.Dataset(X[part["train"]], y[part["train"]], categorical_feature=categorical, params=params)
        valid = lgb.Dataset(X[part["valid"]], y[part["valid"]], reference=train, params=params)
        history = {}
        model = lgb.train(params, train, args.rounds, valid_sets=[train, valid], valid_names=["学習", "検証"],
                          callbacks=[lgb.record_evaluation(history),
                                     lgb.early_stopping(args.patience, first_metric_only=True, verbose=False)])
        metric = next(iter(history["検証"]))
        return model, history, history["検証"][metric][model.best_iteration - 1]

    base = default_params(task, classes, int(part["train"].sum()), args.seed) | override
    params, (model, history, best_loss) = base, fit(base)
    trials = [{"trial": 0, "valid_loss": best_loss}]
    rng = np.random.default_rng(args.seed)
    for number in range(1, args.tune + 1):
        candidate = base | random_params(rng) | override
        fitted = fit(candidate)
        trials.append({"trial": number, "valid_loss": fitted[2],
                       **{k: v for k, v in candidate.items() if base.get(k) != v}})
        if fitted[2] < best_loss:
            params, (model, history, best_loss) = candidate, fitted
        if number % 10 == 0:
            print(f"設定の探索 {number}/{args.tune}: 検証誤差の最小値 {best_loss:.5g}")

    best_iteration = model.best_iteration
    test = part["test"]
    pred = np.asarray(model.predict(X[test], num_iteration=best_iteration))
    y_test = y[test]
    last_path = data / "baseline_last.npy"
    last = np.load(last_path, allow_pickle=False)[test] if last_path.exists() else None
    result = ev.evaluate(task, y_test, pred, y[part["train"]], last, args.seed)
    notes = result["notes"]
    if best_iteration >= args.rounds:
        notes.append("木の本数が上限に達しました。--rounds を増やすか、learning_rate を上げてください。")
    if best_iteration <= 5:
        notes.append("ごくわずかな本数で学習が止まりました。特徴量と目的変数の関係が弱い可能性があります。")
    table, contribution, pick = explain(model, X[test], names, best_iteration, seed=args.seed)
    table.to_csv(out / "feature_importance.csv", index=False, encoding="utf-8-sig")
    ev.prediction_frame(task, classes, pred, row_index[test], y_test).to_csv(
        out / "test_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(trials).to_csv(out / "trials.csv", index=False)
    model.save_model(out / "model.txt", num_iteration=best_iteration)
    shutil.copyfile(data / "transform.json", out / "transform.json")
    result.update(best_iteration=best_iteration, params=params, rows={k: int(v.sum()) for k, v in part.items()})
    (out / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    ev.print_result(result)
    metric = next(iter(history["検証"]))
    print(f"木の本数: {best_iteration} / 学習誤差 {history['学習'][metric][best_iteration - 1]:.4g}"
          f" / 検証誤差 {best_loss:.4g}（{metric}）")
    print("効いた変数:", "、".join(table["変数"].head(5)))
    for note in notes:
        print("注意:", note)
    report = ev.Report(out, "LightGBM 解析結果", meta)
    report.accuracy(result)
    make_figures(report, history, best_iteration, table, contribution, X[test][pick], names,
                 set(meta["categorical_features"]))
    report.prediction(task, y_test, pred, classes)
    report.write(result["verdict"], notes, {"採用した木の本数": best_iteration, **params})


if __name__ == "__main__":
    main()
