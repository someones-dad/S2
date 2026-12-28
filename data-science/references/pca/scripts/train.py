"""変換済みデータを主成分分析で少数の軸にまとめ、軸の意味と失われた情報を示す。

例: python train.py --data prepared --out results
    python train.py --data prepared --out results --components 2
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


def fit(X):
    """平均、軸の向き (軸数, 特徴量数)、各軸の分散を返す。"""
    mean = X.mean(axis=0)
    _, size, axes = np.linalg.svd(X - mean, full_matrices=False)
    # 軸の向きは±どちらでも同じなので、最も強く関わる変数が＋になるようにそろえる
    sign = np.sign(axes[np.arange(len(axes)), np.abs(axes).argmax(axis=1)])
    return mean, axes * np.where(sign == 0, 1, sign)[:, None], size ** 2 / (len(X) - 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="convert.py の出力フォルダ")
    p.add_argument("--out", required=True, help="結果を保存するフォルダ")
    p.add_argument("--components", type=int, help="残す軸の数。省略すると、偶然を超える軸だけを残す")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    data, out = Path(args.data), Path(args.out)
    meta, X, _, _, row_index = ev.load_prepared(data, "pca")
    ev.prepare_out(data, out)
    names = meta["feature_names"]
    if len(names) < 2:
        ds.fail("特徴量が1つしかなく、まとめる必要がありません。")
    mean, axes, variance = fit(X)
    limit = min(len(names), len(X) - 1)
    if args.components is not None and not 1 <= args.components <= limit:
        ds.fail(f"--components は1〜{limit}にしてください。")
    ratio = variance / variance.sum()
    total = np.cumsum(ratio)

    # 列ごとに並べ替えて関連を壊したデータでも得られる大きさを、偶然の水準とする
    rng = np.random.default_rng(args.seed)
    null = np.percentile([fit(np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])]))[2]
                          for _ in range(20)], 95, axis=0)
    beyond = variance > null
    meaningful = len(beyond) if beyond.all() else int(beyond.argmin())  # 最初に偶然の水準を下回るまで
    keep = args.components or max(1, meaningful)
    if meaningful == 0:
        verdict = "変数どうしの関連が弱く、少数の軸にまとめる利点はほとんどありません。元の変数をそのまま使ってください。"
    else:
        verdict = f"{len(names)}個の変数を{keep}本の軸にまとめると、元の情報（分散）の{total[keep - 1]:.0%}が残ります。"
    notes = []
    if args.components and args.components > meaningful:
        notes.append(f"偶然の水準を超える軸は{meaningful}本です。それより後ろの軸は解釈しないでください。")
    if meta["category_labels"]:
        notes.append("カテゴリは0/1の列に展開しています。数値と尺度が異なるため、カテゴリの寄与は目安として見てください。")

    scores = (X - mean) @ axes[:keep].T
    labels = [f"第{i + 1}主成分" for i in range(keep)]
    # 負荷量: 元の変数と軸の相関。±1に近いほど、その変数が軸の意味を決めている
    spread = np.where(X.std(axis=0, ddof=1) > 1e-9, X.std(axis=0, ddof=1), np.nan)
    loading = np.nan_to_num(axes[:keep] * np.sqrt(variance[:keep])[:, None] / spread)
    pd.DataFrame(scores, columns=labels).assign(**{"元データの行番号（0始まり）": row_index}).sort_values(
        "元データの行番号（0始まり）").iloc[:, [keep, *range(keep)]].to_csv(out / "scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(loading.T, columns=labels).assign(変数=names).iloc[:, [keep, *range(keep)]].to_csv(
        out / "loadings.csv", index=False, encoding="utf-8-sig")
    (out / "model.json").write_text(json.dumps({"mean": mean.tolist(), "axes": axes[:keep].tolist()}), encoding="utf-8")
    shutil.copyfile(data / "transform.json", out / "transform.json")
    (out / "metrics.json").write_text(json.dumps(
        {"verdict": verdict, "components": keep, "meaningful": meaningful, "ratio": ratio.tolist(), "notes": notes},
        ensure_ascii=False, indent=1), encoding="utf-8")

    print("判定:", verdict)
    print(f"偶然の水準を超える軸: {meaningful}本")
    for i in range(min(keep, 5)):
        top = np.argsort(-np.abs(loading[i]))[:5]
        print(f"  {labels[i]}（{ratio[i]:.0%}、累計{total[i]:.0%}）: "
              + "、".join(f"{names[j]} {loading[i, j]:+.2f}" for j in top))
    print("（数字は軸との相関。＋と−は逆向きに動く）")
    for note in notes:
        print("注意:", note)

    report = ev.Report(out, "主成分分析 解析結果", meta)
    shown = min(len(variance), 15)
    fig, ax = report.plt.subplots(figsize=(8, 3.8))
    ax.bar(range(1, shown + 1), ratio[:shown], color=[ds.BLUE if i < keep else "#bfbfbf" for i in range(shown)], width=0.7)
    ax.plot(range(1, shown + 1), (null / variance.sum())[:shown], color=ds.ORANGE, lw=2, marker="o", ms=4)
    ax.annotate("偶然の水準", (shown, (null / variance.sum())[shown - 1]), xytext=(0, 8), textcoords="offset points", ha="right")
    ax.set_xticks(range(1, shown + 1))
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set(xlabel="主成分", ylabel="説明できる情報の割合")
    report.figure(fig, "variance.png", "軸ごとの情報の量",
                  "青が残した軸です。オレンジの線は、変数どうしの関連を壊したデータでも得られる大きさで、これを超える軸に意味があります。")
    from matplotlib.colors import LinearSegmentedColormap
    wide = min(keep, 6)
    pick = np.argsort(-np.abs(loading[:wide]).max(axis=0))[:25]
    pick = pick[np.lexsort((-loading[np.abs(loading[:wide][:, pick]).argmax(axis=0), pick],
                            np.abs(loading[:wide][:, pick]).argmax(axis=0)))]
    fig, ax = report.plt.subplots(figsize=(min(9, 3.5 + 1.1 * wide), 0.4 * len(pick) + 1.2))
    ax.imshow(loading[:wide][:, pick].T, cmap=LinearSegmentedColormap.from_list("d", [ds.BLUE, "#efefef", ds.ORANGE]),
              vmin=-1, vmax=1, aspect="auto")
    for i, j in enumerate(pick):
        for c in range(wide):
            ax.text(c, i, f"{loading[c, j]:+.2f}", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(wide), [f"第{c + 1}\n{ratio[c]:.0%}" for c in range(wide)])
    ax.set_yticks(range(len(pick)), [names[j] for j in pick])
    ax.grid(False)
    report.figure(fig, "loadings.png", "軸の意味（変数との相関）",
                  "色の濃い変数が、その軸の意味を決めています。オレンジは軸と同じ向き、青は逆向きに動く変数です。")
    if keep >= 2:
        fig, ax = report.plt.subplots(figsize=(6.5, 5.5))
        ax.scatter(scores[:, 0], scores[:, 1], s=10, alpha=0.4, color=ds.BLUE, lw=0)
        ax.axhline(0, color=ds.SUB, lw=0.8)
        ax.axvline(0, color=ds.SUB, lw=0.8)
        ax.set(xlabel=f"第1主成分（{ratio[0]:.0%}）", ylabel=f"第2主成分（{ratio[1]:.0%}）")
        report.figure(fig, "scores.png", "データの全体像",
                      f"点が1件です。この図で見えるのは、元の情報の{total[1]:.0%}です。近い点どうしは、似たデータの可能性があります。")
    report.write(verdict, notes, {"残した軸の数": keep, "数の決め方": "指定" if args.components else "偶然の水準を超える軸"})


if __name__ == "__main__":
    main()
