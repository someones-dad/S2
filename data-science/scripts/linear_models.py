"""線形モデル・リッジ回帰・ラッソ回帰で共有する、学習・評価・係数の解釈。

どれも「変数 × 係数」の足し算で予測する。違いは、係数を抑える罰の種類と、結果の見せ方だけ。
  linear / ridge  係数の2乗に罰を与える（L2）。係数は小さくなるが、0にはならない
  lasso           係数の絶対値に罰を与える（L1）。役に立たない変数の係数が、ちょうど0になる
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import ds_common as ds
import evaluation as ev

import numpy as np
import pandas as pd

TITLE = {"linear": "線形モデル", "ridge": "リッジ回帰", "lasso": "ラッソ回帰"}
PENALTIES = [0.01, 0.1, 1, 10, 100, 1000]  # linear で試す強さ。大きいほど係数を0に近づける


def l1_logistic(X, y, classes, penalty, rounds=3000):
    """L1の罰つきロジスティック回帰（加速つき近接勾配法）。目的は「平均の対数損失 + penalty × 係数の絶対値の合計」。"""
    n = len(X)
    Z = np.column_stack([X, np.ones(n)])
    Y = y[:, None].astype(float) if classes == 2 else np.eye(classes)[y]
    rate = n / (np.linalg.norm(Z, 2) ** 2 * (0.25 if classes == 2 else 0.5))
    W = np.zeros((Z.shape[1], Y.shape[1]))
    share = np.clip(Y.mean(axis=0), 1e-6, 1 - 1e-6)
    W[-1] = np.log(share / (1 - share)) if classes == 2 else np.log(share)
    look, speed = W, 1.0
    for _ in range(rounds):
        P = probability(Z @ look)
        step = look - rate * Z.T @ (P - Y) / n
        new = np.sign(step) * np.maximum(np.abs(step) - rate * penalty, 0)
        new[-1] = step[-1]  # 切片には罰を与えない
        if ((look - new) * (new - W)).sum() > 0:  # 行き過ぎたら、加速をやり直す
            speed = 1.0
        faster = (1 + np.sqrt(1 + 4 * speed ** 2)) / 2
        look, change = new + (speed - 1) / faster * (new - W), np.abs(new - W).max()
        W, speed = new, faster
        if change < 1e-6:
            break
    return W[:-1].T, W[-1]


def fit(kind, task, X, y, penalty):
    """係数 (出力数, 特徴量数) と切片 (出力数,) を返す。"""
    from sklearn.linear_model import Lasso, LogisticRegression, Ridge

    if kind == "lasso" and task != "regression":
        return l1_logistic(X, y, int(y.max()) + 1, penalty)
    if task == "regression":
        model = (Lasso(alpha=penalty, max_iter=50000) if kind == "lasso" else Ridge(alpha=penalty)).fit(X, y)
    else:
        # scikit-learn 1.10で正則化の指定が C から alpha（= 1/C）に変わった
        new = "alpha" in LogisticRegression().get_params()
        model = LogisticRegression(**({"alpha": penalty} if new else {"C": 1 / penalty}), max_iter=2000).fit(X, y)
    return np.atleast_2d(model.coef_), np.atleast_1d(model.intercept_)


def candidates(kind, task, X, y) -> list[float]:
    """試す正則化の強さ。"""
    if kind == "linear":
        return PENALTIES
    if kind == "ridge":
        return list(np.logspace(-4, 2, 25) * len(X))
    Y = y - y.mean() if task == "regression" else np.eye(int(y.max()) + 1)[y] - np.bincount(y) / len(y)
    largest = float(np.abs(X.T @ Y).max()) / len(X)  # これより強くすると、全ての係数が0になる
    return list(max(largest, 1e-9) * np.logspace(0, -3, 25))


def probability(z):
    if z.shape[1] == 1:
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def predict(task, coef, intercept, X):
    z = X @ coef.T + intercept
    if task == "regression":
        return z[:, 0]
    return probability(z)[:, 0] if task == "binary" else probability(z)


def coefficient_table(kind, task, names, classes, coef, draws, stats, numeric) -> pd.DataFrame:
    """係数と95%区間。数値の変数は、元の単位で1増えたときの値も示す。"""
    low, high = np.percentile(draws, [2.5, 97.5], axis=0) if len(draws) else (coef * np.nan, coef * np.nan)
    rows = []
    for k in range(len(coef)):
        for j, name in enumerate(names):
            row = {"変数": name, "係数": coef[k, j], "下限": low[k, j], "上限": high[k, j],
                   "元の単位で1増えたとき": coef[k, j] / stats[name]["std"] if name in numeric else coef[k, j]}
            if kind == "lasso":
                row["選ばれた割合"] = float(np.mean(draws[:, k, j] != 0)) if len(draws) else np.nan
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


def path_figure(report, names, classes, task, trials, penalty) -> None:
    """正則化を強めたときに、係数がどう縮むか。"""
    trials = sorted(trials, key=lambda t: t[1])
    grid = np.array([t[1] for t in trials])
    paths = np.array([t[2].ravel() for t in trials])
    here = int(np.argmin(np.abs(grid - penalty)))
    top = np.argsort(-np.abs(paths[here]), kind="stable")[:3]
    fig, ax = report.plt.subplots(figsize=(8, 4))
    for j in range(min(paths.shape[1], 300)):
        if j not in top:
            ax.plot(grid, paths[:, j], color="#c4c4c4", lw=1)
    for j, color in zip(top, (ds.BLUE, ds.ORANGE, ds.AQUA)):
        k, name = divmod(j, len(names))
        ax.plot(grid, paths[:, j], color=color, lw=2.2, label=names[name] + (f"［{classes[k]}］" if task == "multiclass" else ""))
    ax.axvline(penalty, color=ds.INK, lw=1, ls="--")
    ax.axhline(0, color=ds.SUB, lw=0.8)
    ax.set_xscale("log")
    ax.set(xlabel="正則化の強さ（右ほど強い）", ylabel="係数")
    ax.legend(frameon=False, fontsize=9, ncols=3, loc="lower right", bbox_to_anchor=(1, 1))
    report.figure(fig, "path.png", "正則化を強めたときの係数の動き",
                  "破線が、検証データで選んだ強さです。色つきは、選んだ強さで係数が大きい3つの変数です。左端で大きく乱れ、右で落ち着く変数ほど、正則化の効果が出ています。")


def main(kind: str, doc: str) -> None:
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="convert.py の出力フォルダ")
    p.add_argument("--out", required=True, help="結果を保存するフォルダ")
    p.add_argument("--penalty", type=float, help="正則化の強さ。省略すると検証データで選ぶ")
    p.add_argument("--bootstrap", type=int, default=100, help="係数の区間を求めるための再学習の回数")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.penalty is not None and args.penalty <= 0:
        ds.fail("--penalty は0より大きい値にしてください。")

    data, out = Path(args.data), Path(args.out)
    meta, X, y, split, row_index = ev.load_prepared(data, kind)
    ev.prepare_out(data, out)
    task, classes, names = meta["task"], meta["classes"], meta["feature_names"]
    train, valid, test = (split == k for k in range(3))
    if task != "regression" and len(np.unique(y[train])) < len(classes):
        ds.fail("学習データに現れないクラスがあります。件数の少ないクラスをまとめるか、除いてください。")

    # 正則化の強さは検証データで選ぶ
    trials = []
    for penalty in [args.penalty] if args.penalty else candidates(kind, task, X[train], y[train]):
        coef, intercept = fit(kind, task, X[train], y[train], penalty)
        measured = ev.score(task, y[valid], predict(task, coef, intercept, X[valid]))
        trials.append((measured["rmse" if task == "regression" else "logloss"], penalty, coef, intercept))
    valid_loss, penalty, coef, intercept = min(trials, key=lambda t: t[0])
    if kind == "lasso":  # 検証誤差の差が1%以内なら、変数が最も少ないものを選ぶ
        valid_loss, penalty, coef, intercept = max((t for t in trials if t[0] <= valid_loss * 1.01), key=lambda t: t[1])

    pred = predict(task, coef, intercept, X[test])
    last_path = data / "baseline_last.npy"
    last = np.load(last_path)[test] if last_path.exists() else None
    result = ev.evaluate(task, y[test], pred, y[train], last, args.seed)

    # 学習データを引き直して係数のばらつきを見る
    rng, draws, pool = np.random.default_rng(args.seed), [], np.flatnonzero(train)
    for _ in range(args.bootstrap):
        pick = rng.choice(pool, len(pool))
        if task == "regression" or len(np.unique(y[pick])) == len(classes):
            draws.append(fit(kind, task, X[pick], y[pick], penalty)[0])
    transform = json.loads((data / "transform.json").read_text(encoding="utf-8"))
    flags = {f"{c['name']}={v}" for c in transform["columns"] if c["kind"] == "category" for v in c["categories"]}
    base_name = lambda n: n.split("（")[0] if meta["window"] else n  # noqa: E731  窓で切り出した列は元の列の値で戻す
    numeric = {n for n in names if base_name(n) not in flags}
    stats = {n: transform["stats"][base_name(n)] for n in numeric}
    table = coefficient_table(kind, task, names, classes, coef, np.array(draws), stats, numeric)

    residual = y[train] - predict(task, coef, intercept, X[train]) if task != "multiclass" else np.zeros(int(train.sum()))
    notes = result["notes"] = result["notes"] + diagnose(X[train], residual, names, numeric)
    if train.sum() < 10 * len(names):
        notes.append(f"特徴量{len(names)}個に対して学習データが{int(train.sum())}件と少なく、係数が不安定になりやすい状態です。")

    main_metric = "rmse" if task == "regression" else "logloss"
    plain = None
    if kind != "linear":  # 比べるために、罰をほぼ0にした場合の精度も求める
        plain = ev.score(task, y[test], predict(task, *fit("ridge", task, X[train], y[train], 1e-6 * train.sum()), X[test]))[main_metric]
        result["without_penalty"] = {main_metric: plain}
    kept = None
    if kind == "lasso":
        kept = [names[j] for j in np.flatnonzero(np.abs(coef).max(axis=0))]
        result["selected"] = kept
        if not kept:
            notes.append("全ての係数が0になりました。どの変数も、予測の役に立つとは言えません。")
        unstable = [f"{r['変数']}（{r['選ばれた割合']:.0%}）" for _, r in table.iterrows() if r["係数"] != 0 and r["選ばれた割合"] < 0.8]
        if unstable:
            notes.append(f"データが少し変わると選ばれなくなる変数があります: {'、'.join(unstable[:5])}。重要と言い切らないでください。")

    table.to_csv(out / "coefficients.csv", index=False, encoding="utf-8-sig")
    ev.prediction_frame(task, classes, pred, row_index[test], y[test]).to_csv(
        out / "test_predictions.csv", index=False, encoding="utf-8-sig")
    (out / "model.json").write_text(json.dumps({"coef": coef.tolist(), "intercept": intercept.tolist()}), encoding="utf-8")
    shutil.copyfile(data / "transform.json", out / "transform.json")
    result.update(penalty=penalty, valid_loss=valid_loss,
                  rows={"train": int(train.sum()), "valid": int(valid.sum()), "test": int(test.sum())})
    (out / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    ev.print_result(result)
    print(f"正則化の強さ: {penalty:.4g} / 検証誤差 {valid_loss:.4g}"
          + (f" / 正則化なしのテスト{main_metric} {plain:.4g}" if plain is not None else ""))
    if kept is not None:
        print(f"残った変数: {len(names)}個のうち{len(kept)}個")
    unit = {"regression": "目的変数の増減", "binary": f"「{(classes or ['', ''])[-1]}」の対数オッズの増減",
            "multiclass": "各クラスの選ばれやすさの増減"}[task]
    print(f"係数の大きい変数（数値は1標準偏差、0/1の列は該当時の{unit}）:")
    for _, row in table[table["係数"] != 0].head(8).iterrows():
        unsure = "" if row["下限"] * row["上限"] > 0 else "（区間が0をまたぐ）"
        label = f"[{row['クラス']}] " if task == "multiclass" else ""
        detail = f"（選ばれた割合 {row['選ばれた割合']:.0%}）" if kind == "lasso" else f"（{row['下限']:+.3g}〜{row['上限']:+.3g}）{unsure}"
        print(f"  {label}{row['変数']}: {row['係数']:+.3g}{detail}")
    for note in notes:
        print("注意:", note)

    report = ev.Report(out, f"{TITLE[kind]} 解析結果", meta)
    report.accuracy(result)
    if plain is not None:
        report.heading("正則化の効果", f"罰を与えずに同じデータで学習した場合と、テストデータの誤差（{ev.LABEL[main_metric]}）を比べました。")
        report.table(["モデル", "誤差"], [[TITLE[kind], f"{result['test'][main_metric]:.4g}"], ["正則化なし", f"{plain:.4g}"]])
        if len(trials) > 1:
            path_figure(report, names, classes, task, trials, penalty)
    top = (table[table["係数"] != 0] if table["係数"].any() else table).head(15).iloc[::-1]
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
                  "数値の変数は1標準偏差あたり、0/1の列は該当したときの値です。係数は関連の強さで、原因であることは示しません。"
                  + ("ラッソの帯は、選ばれなかった場合の0も含みます。" if kind == "lasso" else ""))
    if kind == "lasso":
        report.heading("選ばれやすさ", f"学習データを{len(draws)}回引き直したとき、係数が0にならなかった割合です。100%に近いほど、安定して選ばれています。")
        ranked = table.groupby("変数")["選ばれた割合"].max().sort_values(ascending=False)
        report.table(["変数", "選ばれた割合", "今回の結果"], [[k, f"{v:.0%}", "残った" if k in kept else "外れた"] for k, v in ranked.head(30).items()])
    report.heading("元の単位で見た係数", "数値の変数が1増えたときの変化です（他の変数が同じ場合）。")
    report.table(["変数", *(["クラス"] if task == "multiclass" else []), "1増えたときの変化"],
                 [[r["変数"], *([r["クラス"]] if task == "multiclass" else []), f"{r['元の単位で1増えたとき']:+.4g}"]
                  for _, r in table.head(20).iterrows()])
    report.prediction(task, y[test], pred, classes)
    report.write(result["verdict"], notes, {"正則化の強さ": f"{penalty:.4g}", "係数の再学習": f"{len(draws)}回"})



def predict_new(X, model_dir, transform, rows):
    """predict.py から呼ばれ、保存した係数で新しいデータを予測する。"""
    model = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    pred = predict(transform["task"], np.array(model["coef"]), np.array(model["intercept"]), X)
    return ev.prediction_frame(transform["task"], transform["classes"], pred, rows)
