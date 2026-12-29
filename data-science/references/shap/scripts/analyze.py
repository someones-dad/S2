"""SHAP: 学習済みモデルの予測を「どの変数が、どれだけ動かしたか」に分ける。

例: python analyze.py customers.csv --model results --out shap
    python analyze.py customers.csv --model results --row 12 --out shap
    python analyze.py 新しい1件.csv --model results --background customers.csv --row 0 --out shap
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
import evaluation as ev  # noqa: E402

USABLE = ("linear", "ridge", "lasso", "decision-tree", "random-forest", "lightgbm")
BUDGET = 400_000  # 予測し直す回数の上限


def shapley(f, X, B, groups: list[list[int]], rng):
    """各行のSHAP値 (件数, 変数) と、そのぶれ（標準誤差）、基準（背景データの予測の平均）を返す。

    背景の1件から始め、変数を1つずつ本人の値に入れ替えて、予測の動きを記録する。入れ替える順番で
    動きが変わるため、順番を無作為に決め、その逆順も試して平均する。合計は必ず「予測 − 基準」になる。
    """
    import numpy as np

    n, m = len(X), len(groups)
    each = np.zeros((len(B), n, m))
    start = f(B)
    for k, z in enumerate(B):
        order = rng.permutation(m)
        walk = []
        for path in (order, order[::-1]):
            now = np.tile(z, (n, 1))
            for g in path[:-1]:
                now[:, groups[g]] = X[:, groups[g]]
                walk.append(now.copy())
        walk.append(X)
        value = f(np.concatenate(walk)).reshape(len(walk), n)
        for r, path in enumerate((order, order[::-1])):
            steps = np.vstack([np.full((1, n), start[k]), value[r * (m - 1):(r + 1) * (m - 1)], value[-1:]])
            each[k][:, path] += np.diff(steps, axis=0).T / 2
    return each.mean(axis=0), each.std(axis=0, ddof=1) / len(B) ** .5, float(start.mean())


def load_function(model: Path):
    """学習結果のフォルダから、(予測の表を返す関数, 変換の記録) を作る。"""
    if not (model / "transform.json").is_file():
        ds.fail(f"{model} に学習結果がありません。--model には train.py の出力フォルダを指定してください。")
    transform = json.loads((model / "transform.json").read_text(encoding="utf-8"))
    method = transform["method"]
    if method not in USABLE:
        ds.fail(f"手法 {method} のモデルには使えません。使える手法: {', '.join(USABLE)}")
    if method == "lightgbm":
        ds.import_lightgbm()  # 起動し直すことがあるため、時間のかかる処理の前に呼ぶ
    spec = importlib.util.spec_from_file_location("predict_part", ds.REFERENCES / method / "scripts" / "predict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    function = getattr(module, "predict", None) or module.linear_models.predict_new
    return function, transform


def readable(X, groups, names, transform):
    """変数ごとの、人が読める値（標準化と番号・0/1への置き換えを元に戻す）。数値なら float、区分なら文字の配列。"""
    import numpy as np

    stats, spec = transform["stats"], transform["input"]
    categories = {c["name"]: c["categories"] for c in transform["columns"] if c["kind"] == "category"}
    found = {}
    for label, js in groups.items():
        base = label.partition("（")[0] if label not in categories else label
        if base in categories and spec["categorical"] == "onehot":
            raw = X[:, js]  # 0/1の列は標準化されていない
            text = [names[j].partition("=")[2].rpartition("（")[0] or names[j].partition("=")[2] for j in js]
            on = raw.max(axis=1) > .5
            found[label] = np.where(on, np.array(text, dtype=object)[raw.argmax(axis=1)], "その他")
        elif base in categories:
            code = X[:, js[0]]
            known = ~np.isnan(code) & (code >= 0) & (code < len(categories[base]))
            found[label] = np.where(known, np.array(categories[base], dtype=object)[np.where(known, code, 0).astype(int)], "その他")
        else:
            v = X[:, js[0]].astype(float)
            if spec["scaling"] == "standard" and names[js[0]] in stats:
                s = stats[names[js[0]]]
                v = v * s["std"] + s["mean"]
            found[label] = v
    return found


def direction(v, phi) -> str:
    """値と、予測を動かした向きの関係を言葉にする。"""
    import numpy as np
    import pandas as pd
    from scipy import stats

    if v.dtype == object:
        mean = pd.Series(phi).groupby(v).agg(["mean", "size"])
        mean = mean[mean["size"] >= max(3, .02 * len(v))]["mean"]
        if len(mean) < 2:
            return "ほとんどが同じ区分"
        return f"「{mean.idxmax()}」で上がり、「{mean.idxmin()}」で下がる"
    keep = ~np.isnan(v)
    if keep.sum() < 10 or np.ptp(v[keep]) == 0 or np.ptp(phi[keep]) == 0:
        return "-"
    r = stats.spearmanr(v[keep], phi[keep])[0]
    return "大きいほど上がる" if r > .6 else "大きいほど下がる" if r < -.6 else "一方向ではない（図で確認）"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", help="説明したいデータ（学習に使った表か、同じ列の新しい表）")
    p.add_argument("--model", required=True, help="train.py の出力フォルダ")
    p.add_argument("--out", required=True, help="結果を保存するフォルダ")
    p.add_argument("--row", type=int, action="append", help="理由を知りたい行（元データの行番号、0始まり）。何度でも指定できる")
    p.add_argument("--class", dest="kind", help="分類で、確率を説明するクラス")
    p.add_argument("--background", help="比べる基準にするデータ。省略すると data 自身")
    p.add_argument("--count", type=int, default=200, help="全体の傾向を見るために説明する件数")
    p.add_argument("--sheet", help="Excelのシート名")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.count < 1:
        ds.fail("--count は1以上にしてください。")
    model, out = Path(args.model), Path(args.out)
    if out.resolve() == model.resolve():
        ds.fail("--out には、--model とは別のフォルダを指定してください。")
    function, transform = load_function(model)

    import numpy as np
    import pandas as pd
    import trees

    def load(path):
        with contextlib.redirect_stdout(io.StringIO()):  # 変換の詳しい記録は、変換のときに見ているので出さない
            X, rows, _ = ev.transform_new(path, model, args.sheet)
        return X, rows

    X, rows = load(args.data)
    names, task, classes, notes = transform["feature_names"], transform["task"], transform["classes"], []
    if X.ndim != 2:
        ds.fail("1件が1行の表で学習したモデルだけに使えます。")
    base_X = load(args.background)[0] if args.background else X
    if len(base_X) < 20:
        ds.fail(f"基準にするデータが{len(base_X)}件しかありません。--background に、学習に使った表を指定してください（最低20件）。")
    groups = trees.group_columns(names, transform)
    labels, columns = list(groups), list(groups.values())
    if len(labels) < 2:
        ds.fail("変数が1つしかないため、予測を分ける相手がありません。")

    if task == "regression":
        name, unit, scale = f"予測した{transform['options']['target'] or '値'}", "", 1
        f = lambda A: function(A, model, transform, np.arange(len(A)))["予測"].to_numpy(float)  # noqa: E731
    else:
        kind = args.kind or (classes[1] if task == "binary" else None)
        if kind is None:
            kind = pd.Series(function(X, model, transform, rows)["予測"]).mode()[0]
            notes.append(f"最も多く予測された「{kind}」の確率を説明しました。ほかの種類は --class で指定してください（{', '.join(map(str, classes[:10]))}）。")
        if str(kind) not in map(str, classes):
            ds.fail(f"--class は {', '.join(map(str, classes[:20]))} から選んでください。")
        name, unit, scale = f"「{kind}」の確率", "%", 100
        f = lambda A: 100 * function(A, model, transform, np.arange(len(A)))[f"確率_{kind}"].to_numpy(float)  # noqa: E731

    rng = np.random.default_rng(args.seed)
    asked = args.row or []
    place = {int(r): i for i, r in enumerate(rows)}
    if missing := [r for r in asked if r not in place]:
        ds.fail(f"行 {missing[0]} はありません。行番号は {min(place)}〜{max(place)} です（見出しの次の行が0）。")
    pick = rng.choice(len(X), min(args.count, len(X)), replace=False)
    pick = np.array([*(place[r] for r in asked), *(i for i in np.sort(pick) if int(rows[i]) not in asked)])
    size = int(np.clip(BUDGET // (2 * len(labels) * len(pick)), 20, 100))
    B = base_X[rng.choice(len(base_X), min(size, len(base_X)), replace=False)]
    phi, error, base = shapley(f, X[pick], B, columns, rng)
    predicted = f(X[pick])
    shown = readable(X[pick], groups, names, transform)
    power = np.abs(phi).mean(axis=0)
    rank = np.argsort(-power)
    whole = len(pick) >= 20
    text = lambda v: f"{v:+.1f}" if scale == 100 else ("+" if v >= 0 else "−") + ds.short(abs(v))  # noqa: E731
    level = lambda v: f"{v:.1f}%" if scale == 100 else ds.short(v)  # noqa: E731
    show = lambda v: str(v) if isinstance(v, str) else "欠損" if np.isnan(v) else ds.short(v)  # noqa: E731
    ways = {j: direction(shown[labels[j]], phi[:, j]) for j in rank} if whole else {}

    # 分け方のあいまいさを確かめる
    single = [(label, js[0]) for label, js in groups.items() if len(js) == 1 and np.nanstd(base_X[:, js[0]]) > 0]
    if len(single) > 1:
        r = np.abs(pd.DataFrame(base_X[:5000][:, [j for _, j in single]]).corr().to_numpy())
        pairs = [(single[i][0], single[k][0]) for i in range(len(single)) for k in range(i) if r[i, k] > .85]
        leading = {labels[j] for j in rank[:8]}
        if pairs := [q for q in pairs if leading & set(q)]:
            notes.append("ほぼ同じ動きをする変数があり、貢献を分け合っています: " + "、".join(f"{b}と{a}" for a, b in pairs[:3]) + "。どちらが効いているかは決められません。")
    top_error = float((error[:, rank[0]] / max(power[rank[0]], 1e-12)).mean())
    if top_error > .3:
        notes.append("計算のぶれが大きめです。小さな貢献の順位は入れ替わることがあります。--count を減らすと、1件あたりの計算が増えて安定します。")
    if len(X) > len(pick) and whole:
        notes.append(f"全体の傾向は、{len(X):,}件から選んだ{len(pick):,}件で求めました。")
    if power.max() < 1e-9:
        notes.append("どの変数を動かしても予測が変わりません。モデルが規則を学べていない可能性があります。")

    out.mkdir(parents=True, exist_ok=True)
    report = ev.Report(out, "SHAP 予測の理由", {"warnings": [], "classes": None, "task": "describe", "target": None, "source": Path(args.data).name,
                                           "summary": f"{transform['method']} のモデル・{len(pick):,}件を説明"})
    plt = report.plt
    report.heading("この結果の読み方", f"基準（基準データの予測の平均）は {level(base)} です。そこから、それぞれの変数が予測を何{'ポイント' if unit else ''}押し上げ、押し下げたかを示します。全部足すと、その1件の予測になります。")
    if whole:
        best = rank[:12][::-1]
        fig, axes = plt.subplots(1, 2, figsize=(11, .42 * len(best) + 1.6), sharey=True, width_ratios=[1, 1.5])
        axes[0].barh(range(len(best)), power[best], color=ds.BLUE, height=.6)
        axes[0].set_yticks(range(len(best)), [labels[j] for j in best])
        axes[0].set_xlabel(f"動かした大きさの平均{'（ポイント）' if unit else ''}")
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("value", ["#9dc8f7", "#1757ac"])
        for i, j in enumerate(best):
            v = shown[labels[j]]
            jitter = i + rng.uniform(-.27, .27, len(pick))
            if v.dtype == object:
                axes[1].scatter(phi[:, j], jitter, s=10, color="#a5a5a5", lw=0)
            else:
                axes[1].scatter(phi[:, j], jitter, s=10, c=pd.Series(v).rank(pct=True).fillna(.5), cmap=cmap, vmin=0, vmax=1, lw=0)
        axes[1].axvline(0, color=ds.INK, lw=1)
        axes[1].set_xlabel(f"SHAP値{'（ポイント）' if unit else ''}。濃い青は値が大きい、薄い青は小さい、灰色は区分")
        for ax in axes:
            ax.grid(axis="y", visible=False)
        fig.tight_layout()
        report.figure(fig, "summary.png", "全体で、予測を動かした変数", "左は動かした大きさの平均、右は1件が1つの点です。右の図で濃い点が右側に集まれば、値が大きいほど予測が上がります。")
        report.table(["変数", "動かした大きさの平均", "向き"], [[labels[j], text(power[j])[1:], ways[j]] for j in rank[:12]])
        numeric = [j for j in rank if shown[labels[j]].dtype != object and power[j] > 0][:4]
        if numeric:
            shape = (1, len(numeric)) if len(numeric) < 3 else (2, 2)
            fig, axes = plt.subplots(*shape, figsize=(9, 3.3 * shape[0]), squeeze=False)
            for ax in axes.flat[len(numeric):]:
                ax.axis("off")
            for ax, j in zip(axes.flat, numeric):
                ax.scatter(shown[labels[j]], phi[:, j], s=12, color=ds.BLUE, alpha=.5, lw=0)
                ax.axhline(0, color=ds.INK, lw=1)
                ax.set_xlabel(labels[j])
            for row in axes:
                row[0].set_ylabel("SHAP値")
            fig.tight_layout()
            report.figure(fig, "dependence.png", "値と、予測への効き方", "横軸が変数の値、縦軸が予測を動かした量です。0の線を越える所が、予測が上がり始める境目です。縦の散らばりは、ほかの変数との組み合わせで効き方が変わることを示します。")

    def reasons(i: int, title: str, file: str) -> str:
        """1件の予測を、基準から順に積み上げて示す。"""
        order = np.argsort(-np.abs(phi[i]))
        few, rest = order[:8], order[8:]
        bars = [(f"{labels[j]} = {show(shown[labels[j]][i])}", phi[i, j]) for j in few]
        if len(rest):
            bars.append((f"ほか{len(rest)}個の変数", phi[i, rest].sum()))
        fig, ax = plt.subplots(figsize=(9, .45 * len(bars) + 1.6))
        at = base
        for y, (_, v) in enumerate(bars):
            ax.barh(y, v, left=at, color=ds.ORANGE if v > 0 else ds.BLUE, height=.62)
            ax.annotate(text(v), (max(at, at + v), y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=10)
            at += v
        ax.axvline(base, color=ds.SUB, ls="--", lw=1.2)
        ax.axvline(predicted[i], color=ds.INK, lw=1.5)
        ax.set_yticks(range(len(bars)), [b[0] for b in bars])
        ax.use_sticky_edges = False
        ax.margins(x=.12)
        ax.set(ylim=(len(bars) - .4, -.6), xlabel=f"{name}{'（%）' if unit else ''}　破線: 基準 {level(base)}　実線: この1件 {level(predicted[i])}")
        ax.grid(axis="y", visible=False)
        report.figure(fig, file, title, "上から順に、基準の予測を押し上げた分（オレンジ）と、押し下げた分（青）を積み上げています。")
        return "、".join(f"{b[0]}（{text(b[1])}）" for b in bars[:4])

    told = []
    if asked:
        for i, r in enumerate(asked):
            told.append(f"行{r}: {name} {level(predicted[i])} ← " + reasons(i, f"行{r}の予測の理由", f"row_{r}.png"))
    else:
        for i, word in ((int(predicted.argmax()), "最も高い"), (int(predicted.argmin()), "最も低い")):
            told.append(f"予測が{word}行{rows[pick[i]]}: {level(predicted[i])} ← " + reasons(i, f"予測が{word}1件（行{rows[pick[i]]}）の理由", f"row_{rows[pick[i]]}.png"))
    table = pd.DataFrame({"元データの行番号（0始まり）": rows[pick], "予測": predicted, "基準": base, **{labels[j]: phi[:, j] for j in rank}})
    table.to_csv(out / "shap_values.csv", index=False, encoding="utf-8-sig")

    if asked and not whole:
        verdict = f"行{asked[0]}の{name}は {level(predicted[0])} です。基準の {level(base)} から最も大きく動かしたのは「{labels[int(np.abs(phi[0]).argmax())]}」です。"
    else:
        verdict = f"{name}を最も動かしている変数は、" + "、".join(f"「{labels[j]}」" for j in rank[:3]) + f"です（基準は {level(base)}）。"
    notes.append("示しているのは、モデルが使った手がかりです。原因とは限らず、値を変えれば結果が変わるという意味ではありません。")
    print("判定:", verdict)
    if whole:
        for j in rank[:5]:
            print(f"  {labels[j]}: 平均{text(power[j])[1:]}{'ポイント' if unit else ''}動かす。{ways[j]}")
    for line in told:
        print(" ", line)
    for line in notes:
        print("注意:", line)
    report.write(verdict, notes, {"モデル": transform["method"], "説明した件数": len(pick), "基準にした件数": len(B), "基準": level(base), "seed": args.seed})
    (out / "result.json").write_text(json.dumps({"verdict": verdict, "base": base, "mean_abs": {labels[j]: float(power[j]) for j in rank}, "notes": notes},
                                                ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
