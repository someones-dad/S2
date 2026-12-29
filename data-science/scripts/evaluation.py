"""解析プログラムで共有する、評価・予測・レポートの部品。"""
from __future__ import annotations

import base64
import html
import json
import sys
import tempfile
from pathlib import Path

import ds_common as ds

LABEL = {"rmse": "RMSE（誤差の大きさ）", "mae": "MAE（平均的なずれ）", "r2": "R²（説明できた割合）",
         "auc": "AUC（順位づけの良さ）", "average_precision": "PR-AUC（少数クラスの見つけやすさ）",
         "logloss": "Logloss（確率のずれ）", "accuracy": "正解率", "f1": "F1", "macro_f1": "マクロF1"}
LOWER_IS_BETTER = {"rmse", "mae", "logloss"}


def load_prepared(folder: Path, method: str):
    """convert.py の出力を読む。正解を使わない手法と時系列の手法では y と split は None になる。"""
    import numpy as np

    meta_path = folder / "meta.json"
    if not meta_path.is_file():
        ds.fail(f"{folder} に変換済みデータがありません。先に data-conversion の convert.py を実行してください。")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["method"] != method:
        ds.fail(f"このデータは手法 {meta['method']} 用です。--method {method} で変換し直してください。")
    spec = ds.get_method(method)
    supervised = spec["requires_target"] and spec["input"]["layout"] != "series_2d"
    if supervised and not (folder / "split.npy").exists():
        ds.fail("学習・検証・テストの分割がありません。--apply で作ったデータは predict.py に渡してください。")

    def load(name):
        return np.load(folder / f"{name}.npy", allow_pickle=False)
    return (meta, load("X"), load("y") if supervised else None, load("split") if supervised else None,
            load("row_index"))


def prepare_out(data: Path, out: Path) -> None:
    if out.resolve() == data.resolve():
        ds.fail("--out には、--data とは別のフォルダを指定してください。")
    out.mkdir(parents=True, exist_ok=True)


def score(task: str, y, pred) -> dict[str, float]:
    import numpy as np
    from sklearn import metrics as m

    if task == "regression":
        return {"rmse": float(np.sqrt(np.mean((y - pred) ** 2))), "mae": float(np.mean(np.abs(y - pred))),
                "r2": float(m.r2_score(y, pred))}
    if task == "binary":
        label = (pred >= 0.5).astype(int)
        both = len(np.unique(y)) == 2
        return {"auc": float(m.roc_auc_score(y, pred)) if both else float("nan"),
                "average_precision": float(m.average_precision_score(y, pred)) if both else float("nan"),
                "logloss": float(m.log_loss(y, pred, labels=[0, 1])),
                "accuracy": float(np.mean(label == y)), "f1": float(m.f1_score(y, label, zero_division=0))}
    label = pred.argmax(axis=1)
    return {"accuracy": float(np.mean(label == y)),
            "macro_f1": float(m.f1_score(y, label, average="macro", zero_division=0)),
            "logloss": float(m.log_loss(y, pred, labels=list(range(pred.shape[1]))))}


def bootstrap_interval(task, y, pred, seed, rounds=300) -> dict[str, list[float]]:
    """テストデータを引き直して指標を計算し、件数の少なさによるばらつきを見る。"""
    import numpy as np

    rng = np.random.default_rng(seed)
    results = []
    for _ in range(rounds):
        pick = rng.integers(0, len(y), len(y))
        if task == "regression" or len(np.unique(y[pick])) > 1:
            results.append(score(task, y[pick], pred[pick]))
    return {k: [float(q) for q in np.nanpercentile([r[k] for r in results], [2.5, 97.5])]
            for k in (results[0] if results else {})}


def baselines(task, y_train, n_test, last) -> dict:
    import numpy as np

    if task == "regression":
        found = {"学習データの平均": np.full(n_test, y_train.mean())}
        if last is not None:
            found["直前の値をそのまま使う"] = last
        return found
    if task == "binary":
        return {"クラスの割合をそのまま使う": np.full(n_test, y_train.mean())}
    share = np.bincount(y_train, minlength=int(y_train.max()) + 1) / len(y_train)
    return {"クラスの割合をそのまま使う": np.tile(share, (n_test, 1))}


def evaluate(task, y, pred, y_train, last, seed) -> dict:
    """テストの指標を単純な基準と比べ、使える精度かを判定する。"""
    import numpy as np

    if last is not None and np.isnan(last).any():
        last = None
    test = score(task, y, pred)
    base = {name: score(task, y, value) for name, value in baselines(task, y_train, len(y), last).items()}
    interval = bootstrap_interval(task, y, pred, seed)
    main_metric = "rmse" if task == "regression" else "logloss"
    rival_name, rival = min(((k, v[main_metric]) for k, v in base.items()), key=lambda item: item[1])
    gain = 1 - test[main_metric] / rival if rival > 0 else 0.0
    upper = interval.get(main_metric, [0, float("inf")])[1]
    if gain <= 0:
        verdict = f"単純な基準（{rival_name}）を上回れませんでした。このモデルは使わず、特徴量や目的の設定を見直してください。"
    elif upper >= rival:
        verdict = f"単純な基準（{rival_name}）より誤差が{gain:.0%}小さいものの、95%区間が基準をまたぐため、偶然の可能性が残ります。"
    else:
        verdict = f"単純な基準（{rival_name}）より誤差（{main_metric}）が{gain:.0%}小さく、データの規則性をとらえています。"
    notes = []
    if test.get("auc", 0) > 0.99 or test.get("r2", 0) > 0.995 or (task == "multiclass" and test["accuracy"] > 0.995):
        notes.append("精度が高すぎます。予測時点では手に入らない情報が特徴量に混ざっていないか確認してください。")
    if len(y) < 100:
        notes.append(f"テストが{len(y)}件と少なく、指標のばらつきが大きい状態です。")
    return {"task": task, "verdict": verdict, "test": test, "test_interval": interval, "baselines": base, "notes": notes}


def print_result(result: dict) -> None:
    print("判定:", result["verdict"])
    for key, value in result["test"].items():
        rivals = " / ".join(f"{name} {s[key]:.4g}" for name, s in result["baselines"].items())
        low, high = result["test_interval"].get(key, [float("nan")] * 2)
        print(f"  {LABEL[key]}: {value:.4g}（95%区間 {low:.4g}〜{high:.4g}） 基準: {rivals}")


def prediction_frame(task, classes, pred, rows, y=None):
    """予測を、元データの行番号とクラス名のついた表にする。"""
    import numpy as np
    import pandas as pd

    frame = pd.DataFrame({"元データの行番号（0始まり）": rows})
    if task == "regression":
        if y is not None:
            frame["実際"] = y
        frame["予測"] = pred
        return frame
    proba = np.column_stack([1 - pred, pred]) if task == "binary" else pred
    label = (pred >= 0.5).astype(int) if task == "binary" else proba.argmax(axis=1)
    if y is not None:
        frame["実際"] = [classes[i] for i in y]
    frame["予測"] = [classes[i] for i in label]
    for k, name in enumerate(classes):
        frame[f"確率_{name}"] = proba[:, k]
    return frame


def transform_new(data: str, model_dir: Path, sheet=None):
    """新しいデータに学習時と同じ変換をかけ、(X, 行番号, 変換の記録) を返す。"""
    import numpy as np
    sys.path.insert(0, str(ds.REFERENCES / "data-conversion" / "scripts"))
    import convert

    if not (model_dir / "transform.json").is_file():
        ds.fail(f"{model_dir} に学習結果がありません。train.py の出力フォルダを指定してください。")
    transform = json.loads((model_dir / "transform.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as folder:
        options = [data, "--apply", str(model_dir / "transform.json"), "--out", folder]
        convert.main(options + (["--sheet", sheet] if sheet else []))
        X = np.load(Path(folder) / "X.npy")
        rows = np.load(Path(folder) / "row_index.npy")
        meta = json.loads((Path(folder) / "meta.json").read_text(encoding="utf-8"))
    if meta["feature_names"] != transform["feature_names"]:
        ds.fail("学習時と特徴量の並びが一致しません。学習時と同じ列構成のデータを渡してください。")
    return X, rows, transform


def predict_main(doc: str, function) -> None:
    """各手法の predict.py の共通処理。function(X, 学習結果のフォルダ, 変換の記録, 行番号) が表を返す。"""
    import argparse

    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", help="新しいデータ（目的変数の列はなくてよい）")
    p.add_argument("--model", required=True, help="train.py の出力フォルダ")
    p.add_argument("--out", required=True, help="結果のCSV")
    p.add_argument("--sheet", help="Excelのシート名")
    args = p.parse_args()
    out = Path(args.out)
    if out.resolve() == Path(args.data).resolve():
        ds.fail("--out が入力データと同じです。別の名前を指定してください。")
    X, rows, transform = transform_new(args.data, Path(args.model), args.sheet)
    frame = function(X, Path(args.model), transform, rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.sort_values("元データの行番号（0始まり）").to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{len(frame)}件を処理しました: {out.resolve()}")


class Report:
    """図と表をためて、1ファイルで開けるHTMLレポートにする。"""

    def __init__(self, out: Path, title: str, meta: dict):
        self.out, self.title, self.meta, self.parts = out, title, meta, []
        self.plt = ds.setup_plot()

    def heading(self, title: str, note: str = "") -> None:
        self.parts.append(f"<h2>{html.escape(title)}</h2>" + (f"<p>{html.escape(note)}</p>" if note else ""))

    def figure(self, fig, name: str, title: str, note: str) -> None:
        fig.savefig(self.out / name, dpi=130, bbox_inches="tight")
        self.plt.close(fig)
        self.heading(title, note)
        data = base64.b64encode((self.out / name).read_bytes()).decode()
        self.parts.append(f"<img alt='{html.escape(title)}' src='data:image/png;base64,{data}'>")

    def table(self, head: list, rows: list) -> None:
        def line(cells, tag):
            return "<tr>" + "".join(f"<{tag}>{html.escape(str(c))}</{tag}>" for c in cells) + "</tr>"
        self.parts.append(f"<div class='wrap'><table>{line(head, 'th')}{''.join(line(r, 'td') for r in rows)}</table></div>")

    def accuracy(self, result: dict) -> None:
        n, names = result["rows"], list(result["baselines"])
        self.heading("テストデータでの精度", f"学習{n['train']}件、検証{n['valid']}件、テスト{n['test']}件"
                     f"（分割方法: {self.meta['split_method']}）。テストは学習にも設定選びにも使っていません。")
        rows = []
        for key, value in result["test"].items():
            interval = result["test_interval"].get(key)
            rows.append([LABEL[key] + ("・小さいほど良い" if key in LOWER_IS_BETTER else "・大きいほど良い"), f"{value:.4g}",
                         f"{interval[0]:.4g} 〜 {interval[1]:.4g}" if interval else "-",
                         *(f"{result['baselines'][b][key]:.4g}" for b in names)])
        self.table(["指標", "このモデル", "95%区間", *(f"基準: {b}" for b in names)], rows)

    def prediction(self, task, y, pred, classes) -> None:
        """予測と実際のずれ（回帰は散布図、分類は混同行列）。"""
        import numpy as np
        if task == "regression":
            fig, ax = self.plt.subplots(figsize=(5, 5))
            ax.scatter(pred, y, s=12, alpha=0.45, color=ds.BLUE, lw=0)
            ends = [min(y.min(), pred.min()), max(y.max(), pred.max())]
            ax.plot(ends, ends, color=ds.SUB, lw=1, ls="--")
            ax.set(xlabel="予測", ylabel="実際")
            self.figure(fig, "prediction.png", "予測と実際（テスト）",
                        "破線に近いほど正確です。両端だけ外れる場合は、極端な値を当てにくい状態です。")
            return
        from matplotlib.colors import LinearSegmentedColormap
        label = (pred >= 0.5).astype(int) if task == "binary" else pred.argmax(axis=1)
        k = len(classes)
        matrix = np.zeros((k, k), int)
        np.add.at(matrix, (y, label), 1)
        share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        size = min(10, 2.6 + 0.7 * k)
        fig, ax = self.plt.subplots(figsize=(size, size))
        ax.imshow(share, cmap=LinearSegmentedColormap.from_list("blue", ["#ffffff", "#9dc8f7", "#1757ac"]), vmin=0, vmax=1)
        if k <= 12:
            for i in range(k):
                for j in range(k):
                    ax.text(j, i, f"{matrix[i, j]}\n{share[i, j]:.0%}", ha="center", va="center",
                            color="white" if share[i, j] > 0.55 else ds.INK)
        ax.set_xticks(range(k), classes, rotation=45 if k > 4 else 0)
        ax.set_yticks(range(k), classes)
        ax.set(xlabel="予測", ylabel="実際")
        ax.grid(False)
        self.figure(fig, "prediction.png", "どのクラスをどう間違えたか（テスト）",
                    "左上から右下への対角線が正解です。割合は、実際のクラスごとに計算しています。")

    def write(self, verdict: str, notes: list[str], settings: dict) -> None:
        self.heading("注意点")
        items = "".join(f"<li>{html.escape(str(w))}</li>" for w in self.meta["warnings"] + notes) or "<li>特になし</li>"
        self.parts.append(f"<ul>{items}</ul>")
        self.heading("設定")
        self.table(["項目", "値"], list(settings.items()))
        target = f" / 目的変数: {self.meta['target'] or '配列で指定'}" if self.meta["classes"] or self.meta["task"] in ("regression", "forecast") else ""
        forecast = self.meta["task"] == "forecast"
        size = self.meta.get("summary") or (f"{self.meta['shape'][0]}{'時点' if forecast else '件'} × {'系列' if forecast else '特徴量'}{self.meta['shape'][-1]}")
        (self.out / "report.html").write_text(f"""<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{self.title}</title><style>
body{{font:16px/1.8 "Hiragino Sans","Yu Gothic","Noto Sans JP",Meiryo,sans-serif;color:#191919;background:#fff;max-width:880px;margin:0 auto;padding:40px 20px 80px}}
h1{{font-size:28px;line-height:1.4;margin:0 0 8px}}h2{{font-size:20px;margin:48px 0 8px}}p{{margin:0 0 16px}}
.lead{{font-size:18px;border-top:2px solid #257de0;padding-top:16px;margin-top:24px}}.wrap{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{text-align:left;padding:8px 12px 8px 0;border-bottom:1px solid #e4e4e4;vertical-align:top}}
th{{font-weight:600}}img{{max-width:100%;height:auto}}</style>
<h1>{self.title}</h1><p>データ: {html.escape(self.meta['source'])}（{html.escape(size)}）{html.escape(target)}</p>
<p class="lead">{html.escape(verdict)}</p>{''.join(self.parts)}</html>""", encoding="utf-8")
        print("レポート:", (self.out / "report.html").resolve())
