"""変換済みデータから、Isolation Forestで異常の候補を探し、理由となる変数を示す。

例: python train.py --data prepared --out results
    python train.py --data prepared --out results --rate 0.02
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


def average_depth(n):
    """n件を無作為に区切ったとき、1件が孤立するまでの平均回数。"""
    n = np.asarray(n, dtype=float)
    safe = np.maximum(n, 3)
    return np.where(n <= 1, 0.0, np.where(n == 2, 1.0, 2 * (np.log(safe - 1) + np.euler_gamma) - 2 * (safe - 1) / safe))


def export(forest) -> dict:
    """森を数値の配列に直す（任意のコードを実行しうる形式を避け、安全に共有できるようにする）。"""
    trees = [e.tree_ for e in forest.estimators_]
    width = max(t.node_count for t in trees)

    def stack(field, dtype):
        table = np.full((len(trees), width), -1, dtype)
        for i, t in enumerate(trees):
            table[i, :t.node_count] = getattr(t, field)
        return table
    return {"left": stack("children_left", np.int32), "right": stack("children_right", np.int32),
            "feature": stack("feature", np.int32), "threshold": stack("threshold", np.float64),
            "count": stack("n_node_samples", np.int32), "sample": np.array(forest.max_samples_)}


def anomaly_score(model, X) -> np.ndarray:
    """0.5前後が普通、1に近いほど少ない区切りで孤立する。"""
    X, total = X.astype(np.float32), np.zeros(len(X))  # 木の学習時と同じ精度で比べる
    everyone = np.arange(len(X))
    for left, right, feature, threshold, count in zip(*(model[k] for k in ("left", "right", "feature", "threshold", "count"))):
        node, depth = np.zeros(len(X), int), np.zeros(len(X))
        active = left[node] != -1
        while active.any():
            who, at = everyone[active], node[active]
            node[who] = np.where(X[who, feature[at]] <= threshold[at], left[at], right[at])
            depth[who] += 1
            active = left[node] != -1
        total += depth + average_depth(count[node])
    return 2 ** (-total / len(model["left"]) / average_depth(model["sample"]))


def reasons(model, X, picks, center, top=3):
    """1変数ずつ普通の値に置き換え、スコアが最も下がる変数を理由とみなす。"""
    width = X.shape[1]
    base = anomaly_score(model, X[picks])
    trial = np.repeat(X[picks], width, axis=0)
    spot = np.arange(len(trial))
    trial[spot, spot % width] = np.tile(center, len(picks))
    drop = base[:, None] - anomaly_score(model, trial).reshape(len(picks), width)
    order = np.argsort(-drop, axis=1)[:, :top]
    return [[j for j in row if drop[i, j] > 0.002] for i, row in enumerate(order)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="convert.py の出力フォルダ")
    p.add_argument("--out", required=True, help="結果を保存するフォルダ")
    p.add_argument("--rate", type=float, default=0.01, help="候補として挙げる割合（0.01なら上位1%%）")
    p.add_argument("--trees", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if not 0 < args.rate <= 0.5:
        ds.fail("--rate は0より大きく0.5以下にしてください。")

    from sklearn.ensemble import IsolationForest
    data, out = Path(args.data), Path(args.out)
    meta, X, _, _, row_index = ev.load_prepared(data, "isolation-forest")
    ev.prepare_out(data, out)
    names = meta["feature_names"]
    forest = IsolationForest(n_estimators=args.trees, max_samples=min(256, len(X)), random_state=args.seed).fit(X)
    model = export(forest)
    score = anomaly_score(model, X)
    count = max(1, round(len(X) * args.rate))
    order = np.argsort(-score, kind="stable")
    line = float(score[order[count - 1]])
    center = np.median(X, axis=0)

    detail = order[:min(count, 50)]  # 理由の計算は上位だけ
    why = reasons(model, X, detail, center)
    texts = ["、".join(f"{names[j]}={ds.short(X[i, j])}（中央値{ds.short(center[j])}）" for j in js) or "変数の組み合わせ"
             for i, js in zip(detail, why)]
    table = pd.DataFrame({"元データの行番号（0始まり）": row_index[order], "異常スコア": score[order],
                          "候補": np.arange(len(X)) < count, "主な理由": texts + [""] * (len(X) - len(texts))})
    table.to_csv(out / "anomalies.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(out / "model.npz", threshold_score=line, center=center, **model)
    shutil.copyfile(data / "transform.json", out / "transform.json")

    peak = float(score[order[0]])
    clear = int((score > 0.6).sum())
    if clear == 0:
        verdict = f"はっきり孤立したデータは見つかりませんでした（最大スコア{peak:.2f}）。上位{count}件は、相対的に変わっているという程度です。"
    else:
        verdict = f"スコアが0.6を超える、孤立したデータが{clear}件あります（最大{peak:.2f}）。上位{count}件を候補として挙げました。"
    notes = [f"候補の件数は --rate（{args.rate:g}）で決めた数で、異常と確定した数ではありません。1件ずつ確認してください。"]
    if clear > 2 * count:
        notes.append(f"0.6を超えるデータが候補より多くあります。--rate {clear / len(X):.3f} 程度への変更を検討してください。")
    (out / "metrics.json").write_text(json.dumps(
        {"verdict": verdict, "candidates": count, "threshold": line, "max_score": peak, "over_0.6": clear, "notes": notes},
        ensure_ascii=False, indent=1), encoding="utf-8")

    print("判定:", verdict)
    print("上位の候補（行番号は0始まり）:")
    for i, text in list(zip(detail, texts))[:8]:
        print(f"  行{row_index[i]} スコア{score[i]:.2f}: {text}")
    common = pd.Series([names[j] for js in why for j in js[:1]]).value_counts().head(5)
    print("候補で最も多い理由:", "、".join(f"{name}（{n}件）" for name, n in common.items()) or "なし")
    for note in notes:
        print("注意:", note)

    report = ev.Report(out, "異常検知 解析結果", meta)
    report.heading("異常の候補", "スコアの高い順です。理由は、その変数だけを普通の値に直したときにスコアが大きく下がったものです。")
    report.table(["行番号（0始まり）", "スコア", "主な理由"],
                 [[row_index[i], f"{score[i]:.3f}", t] for i, t in list(zip(detail, texts))[:30]])
    fig, ax = report.plt.subplots(figsize=(8, 3.6))
    edges = np.histogram_bin_edges(score, 50)
    ax.hist(score[order[count:]], edges, color=ds.BLUE, rwidth=0.9, label="その他")
    ax.hist(score[order[:count]], edges, color=ds.ORANGE, rwidth=0.9, label="候補")
    ax.set_yscale("symlog", linthresh=10)  # 少数の候補も見えるようにする
    ax.set_ylim(0)
    ax.legend(frameon=False)
    ax.set(xlabel="異常スコア", ylabel="件数（目盛りは対数）")
    report.figure(fig, "scores.png", "スコアの分布", "右へ離れているほど孤立しています。候補がその他と地続きなら、異常との境目ははっきりしません。")
    leading = [names.index(n) for n in common.index[:2]]
    if len(leading) == 2:
        fig, ax = report.plt.subplots(figsize=(6.5, 5))
        a, b = leading
        ax.scatter(X[order[count:], a], X[order[count:], b], s=9, alpha=0.4, color=ds.BLUE, lw=0, label="その他")
        ax.scatter(X[order[:count], a], X[order[:count], b], s=45, marker="D", color=ds.ORANGE, edgecolor="white", label="候補")
        ax.set(xlabel=names[a], ylabel=names[b])
        ax.legend(frameon=False)
        report.figure(fig, "map.png", "理由に多い2変数で見た候補",
                      "他の変数が理由の候補は、この図では普通の位置に見えることがあります。")
    report.write(verdict, notes, {"候補の割合": args.rate, "候補の境目のスコア": f"{line:.3f}", "木の本数": args.trees})


if __name__ == "__main__":
    main()
