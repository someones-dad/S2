"""変換済みデータで決定木を学習し、精度の評価と、人が読めるルールへの書き出しを行う。

例: python train.py --data prepared --out results
    python train.py --data prepared --out results --max-leaves 6
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
import evaluation as ev  # noqa: E402
import trees  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SIZES = [2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32]


def fit(task, X, y, max_leaves, min_leaf, seed) -> dict:
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    make = DecisionTreeRegressor if task == "regression" else DecisionTreeClassifier
    model = trees.pack([make(max_leaf_nodes=max_leaves, min_samples_leaf=min_leaf, random_state=seed).fit(X, y)],
                       task != "regression")
    if task != "regression":
        # 全員が同じクラスの葉でも確率を0%や100%と言い切らないよう、全体の割合1件分を混ぜる
        count = np.bincount(trees.leaves(model, X)[:, 0], minlength=len(model["left"]))[:, None]
        share = np.bincount(y, minlength=model["value"].shape[1]) / len(y)
        model["value"] = np.where(count > 0, (model["value"] * count + share) / (count + 1), model["value"])
    return model


def describe(name, low, high, transform) -> str:
    """1つの変数についての条件を文章にする。"""
    kinds = {c["name"]: c["kind"] for c in transform["columns"]}
    column = next((c for c in kinds if kinds[c] == "category" and name.startswith(f"{c}=")), None)
    if column:
        return f"{column}が「{name[len(column) + 1:]}」" + ("" if low > -np.inf else "以外")
    if low > -np.inf and high < np.inf:
        return f"{name}が{ds.short(low)}超〜{ds.short(high)}以下"
    return f"{name}が{ds.short(low)}超" if low > -np.inf else f"{name}が{ds.short(high)}以下"


def rules(model, names, transform) -> list[tuple[int, str]]:
    """(葉の番号, 条件の文章) の一覧。同じ変数の条件は1つにまとめる。"""
    found = []

    def walk(node, limits):
        if model["left"][node] < 0:
            found.append((node, " かつ ".join(describe(names[j], *v, transform) for j, v in limits.items()) or "全て"))
            return
        j, cut = int(model["feature"][node]), float(model["threshold"][node])
        low, high = limits.get(j, (-np.inf, np.inf))
        walk(model["left"][node], {**limits, j: (low, min(high, cut))})
        walk(model["right"][node], {**limits, j: (max(low, cut), high)})
    walk(0, {})
    return found


def draw(report, model, names, transform, text_of, weight_of) -> None:
    """木を左から右へ描く。上の枝が「はい」。"""
    order = [node for node, _ in rules(model, names, transform)]
    place = {}

    def locate(node, depth):
        if model["left"][node] < 0:
            place[node] = (depth, order.index(node))
        else:
            a, b = locate(model["left"][node], depth + 1), locate(model["right"][node], depth + 1)
            place[node] = (depth, (a[1] + b[1]) / 2)
        return place[node]
    locate(0, 0)
    shade = lambda w: tuple(1 - (1 - np.array([0.72, 0.85, 0.99])) * (0.1 + 0.9 * w))  # noqa: E731  白から青へ
    deepest = max(d for d, _ in place.values())
    asked = {node: textwrap.fill(describe(names[int(model["feature"][node])], -np.inf, float(model["threshold"][node]), transform)
                                 + "？", 18) for node in place if model["left"][node] >= 0}
    longest = max(len(line) for text in asked.values() for line in text.split("\n"))
    width = max(2.4, 0.145 * longest + 1.5)  # 1段の幅。質問の箱の両側に、枝と「はい・いいえ」が入る余白を取る
    fig, ax = report.plt.subplots(figsize=(width * (deepest + 1), 0.75 * len(order) + 0.8))
    for node, (x, y) in place.items():
        leaf = model["left"][node] < 0
        if leaf:
            text = text_of(node)
        else:
            text = asked[node]
            for child, word in ((model["left"][node], "はい"), (model["right"][node], "いいえ")):
                cx, cy = place[child]
                ax.plot([x, x + 0.4, x + 0.4, cx], [y, y, cy, cy], color="#bbbbbb", lw=1.5, zorder=1)
                ax.text(x + 0.41, cy, word, fontsize=9, color=ds.SUB, va="bottom", ha="left", zorder=3)
        ax.text(x, y, text, ha="center", va="center", fontsize=9.5, zorder=2, color=ds.INK,
                bbox=dict(boxstyle="round,pad=0.45", fc=shade(weight_of(node)) if leaf else "white",
                          ec=ds.BLUE if leaf else "#999999", lw=1.2))
    ax.set(xlim=(-0.5, deepest + 0.5), ylim=(len(order) - 0.4, -0.6))
    ax.axis("off")
    report.figure(fig, "tree.png", "木の全体", "左端から質問に答えて右へ進みます。青い箱が行き着く先で、色が濃いほど値（確率）が高いことを表します。")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="convert.py の出力フォルダ")
    p.add_argument("--out", required=True, help="結果を保存するフォルダ")
    p.add_argument("--max-leaves", type=int, default=12, help="ルールの数の上限。少ないほど読みやすい")
    p.add_argument("--min-leaf", type=int, help="1つのルールに当てはまる最低の件数（省略時は学習データの1%%、最低10件）")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.max_leaves < 2 or (args.min_leaf is not None and args.min_leaf < 1):
        ds.fail("--max-leaves は2以上、--min-leaf は1以上にしてください。")

    data, out = Path(args.data), Path(args.out)
    meta, X, y, split, row_index = ev.load_prepared(data, "decision-tree")
    ev.prepare_out(data, out)
    task, classes, names = meta["task"], meta["classes"], meta["feature_names"]
    transform = json.loads((data / "transform.json").read_text(encoding="utf-8"))
    train, valid, test = (split == k for k in range(3))
    if task != "regression" and len(np.unique(y[train])) < len(classes):
        ds.fail("学習データに現れないクラスがあります。件数の少ないクラスをまとめるか、除いてください。")
    min_leaf = args.min_leaf or max(10, round(0.01 * train.sum()))

    # 検証データの誤差がほぼ最小（1%以内）になる中で、最も小さい木を選ぶ
    trials = []
    for size in sorted({*(s for s in SIZES if s < args.max_leaves), args.max_leaves}):
        model = fit(task, X[train], y[train], size, min_leaf, args.seed)
        measured = ev.score(task, y[valid], trees.predict(model, X[valid], task))
        trials.append((size, measured["rmse" if task == "regression" else "logloss"], model))
    best = min(t[1] for t in trials)
    size, valid_loss, model = next(t for t in trials if t[1] <= best * 1.01)
    if model["left"][0] < 0:
        ds.fail("質問を1つも作れませんでした。特徴量と目的変数の関係が弱いか、件数が足りません。")

    pred = trees.predict(model, X[test], task)
    last_path = data / "baseline_last.npy"
    last = np.load(last_path)[test] if last_path.exists() else None
    result = ev.evaluate(task, y[test], pred, y[train], last, args.seed)
    notes = result["notes"]
    if task == "regression":
        notes += trees.range_note(y[train], y[test])

    # 学習データを引き直し、最初の質問が変わらないかを見る
    source = {j: label for label, columns in trees.group_columns(names, transform).items() for j in columns}
    rng, pool, first = np.random.default_rng(args.seed), np.flatnonzero(train), source[int(model["feature"][0])]
    same, rounds = 0, 30
    for _ in range(rounds):
        pick = rng.choice(pool, len(pool))
        again = fit(task, X[pick], y[pick], 2, min_leaf, args.seed)
        same += again["left"][0] >= 0 and source[int(again["feature"][0])] == first
    if same / rounds < 0.7:
        notes.append(f"データを引き直すと、最初の質問が変わりやすい状態です（同じ変数になったのは{rounds}回中{same}回）。"
                     "ルールは一例として扱ってください。")

    # ルールごとに、学習データとテストデータでの値を並べる
    where_train, where_test = trees.leaves(model, X[train])[:, 0], trees.leaves(model, X[test])[:, 0]
    score_class = None if task == "regression" else len(classes) - 1
    rows = []
    for node, text in rules(model, names, transform):
        a, b = y[train][where_train == node], y[test][where_test == node]
        row = {"葉": node, "条件": text, "学習の件数": len(a), "テストの件数": len(b)}
        if task == "regression":
            row |= {"学習の平均": a.mean(), "テストの平均": b.mean() if len(b) else np.nan}
        elif task == "binary":
            row |= {f"学習の「{classes[1]}」の割合": a.mean(), f"テストの「{classes[1]}」の割合": b.mean() if len(b) else np.nan}
        else:
            top = int(np.bincount(a).argmax())
            row |= {"予測": classes[top], "学習での割合": np.mean(a == top), "テストでの割合": np.mean(b == top) if len(b) else np.nan}
        rows.append(row)
    table = pd.DataFrame(rows)
    value, checked = table.columns[-2:]
    table = table.sort_values(value, ascending=False)

    table.drop(columns="葉").to_csv(out / "rules.csv", index=False, encoding="utf-8-sig")
    ev.prediction_frame(task, classes, pred, row_index[test], y[test]).to_csv(
        out / "test_predictions.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(out / "model.npz", **model)
    shutil.copyfile(data / "transform.json", out / "transform.json")
    result.update(leaves=len(table), min_leaf=min_leaf, first_split_stability=same / rounds,
                  rows={"train": int(train.sum()), "valid": int(valid.sum()), "test": int(test.sum())})
    (out / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    number = (lambda v: "-" if np.isnan(v) else ds.short(v)) if task == "regression" else (
        lambda v: "-" if np.isnan(v) else f"{v:.0%}")
    ev.print_result(result)
    print(f"ルール{len(table)}個（{value} → テスト）:")
    for _, r in table.head(16).iterrows():
        head = f"{r['予測']} " if task == "multiclass" else ""
        print(f"  {head}{number(r[value])} → {number(r[checked])}（テスト{r['テストの件数']}件）: {r['条件']}")
    if len(table) > 16:
        print(f"  ほか{len(table) - 16}個は rules.csv を参照")
    for note in notes:
        print("注意:", note)

    report = ev.Report(out, "決定木 解析結果", meta)
    report.accuracy(result)
    lookup, spread = table.set_index("葉"), table[value].max() - table[value].min()

    def text_of(node):
        r = lookup.loc[node]
        head = f"「{r['予測']}」" if task == "multiclass" else f"「{classes[score_class]}」" if task == "binary" else "平均 "
        return f"{head}{number(r[value])}\n{r['学習の件数']}件"
    draw(report, model, names, transform, text_of,
         lambda node: (lookup.loc[node, value] - table[value].min()) / spread if spread > 0 else 0.5)
    report.heading("ルールの一覧", "学習とテストの値が近いルールほど、新しいデータでも当てはまると期待できます。"
                   "テストの件数が少ないルールは、値が大きくぶれます。")
    keep = [c for c in table.columns if c != "葉"]
    report.table(keep, [[number(r[c]) if c in (value, checked) else r[c] for c in keep] for _, r in table.iterrows()])
    report.prediction(task, y[test], pred, classes)
    report.write(result["verdict"], notes, {"ルールの数": len(table), "ルールの数の上限": args.max_leaves,
                                            "1ルールの最低件数": min_leaf, "最初の質問の安定度": f"{rounds}回中{same}回同じ変数"})


if __name__ == "__main__":
    main()
