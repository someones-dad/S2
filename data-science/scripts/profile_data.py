"""データを診断し、使える手法の候補を示す。

例: python profile_data.py data.csv --target 解約
    python profile_data.py --list
"""
from __future__ import annotations

import argparse
import warnings

import ds_common as ds

import pandas as pd  # noqa: E402

import columns  # noqa: E402


def looks_like_time(col) -> bool:
    """日付らしい列か（「2025-04」「2025/4/1」「2025年4月」や、日時型）。"""
    if pd.api.types.is_datetime64_any_dtype(col):
        return True
    text = col.dropna().astype(str)
    return len(text) > 0 and bool(text.str.match(r"^(19|20)\d{2}[-/年.]\d{1,2}|^(19|20)\d{2}(0[1-9]|1[0-2])([0-3]\d)?$").all())


def show_methods() -> None:
    for spec in ds.load_methods().values():
        print(f"- {spec['id']}: {spec['summary']}（{', '.join(spec['tasks'])}）")


def judge(spec: dict, task: str | None, rows: int, series: bool) -> tuple[str, list[str]]:
    """method.json の要件とデータを照合し、判定と理由を返す。"""
    if "describe" in spec["tasks"]:  # データの性質を調べる手法
        return "調査", []
    if "sequence" in spec["tasks"]:  # 文字列を別の文字列に変換する手法
        return "文字列", []
    if spec["input"] is None:  # 表から学ばず、最適な決め方を計算する手法
        return "計算", []
    if spec["requires_target"] != (task is not None):
        return "対象外", []
    if "forecast" in spec["tasks"]:
        if not series:
            return "不適", ["日時の列と、数値の目的変数が必要です"]
    elif task is not None and task not in spec["tasks"]:
        return "不適", [f"{task} に対応していません"]
    if rows < spec["min_rows"]:
        return "不適", [f"{rows}件では少なすぎます（最低の目安 {spec['min_rows']}件）"]
    if rows < spec["recommended_rows"]:
        return "注意", [f"{rows}件は少なめです（推奨 {spec['recommended_rows']}件以上）。過学習と評価のばらつきに注意"]
    return "適合", []


TASKS = {"regression": "数値の予測", "binary": "2分類", "multiclass": "多クラス分類",
         "clustering": "グループ分け", "dimension_reduction": "変数の要約", "anomaly": "異常の発見", "forecast": "時系列のこの先の予測",
         "optimize": "制約の中での最適な組み合わせ", "sequential": "順に決める問題の最適な決め方",
         "sequence": "文字列の変換", "describe": "データの性質の調査"}
MAX_COLUMNS = 40  # 表示する列の上限。出力が長くなりすぎるのを防ぐ


def describe_columns(df, target) -> None:
    lines = []
    print("\n列名 | 型 | 欠損率 | 種類数 | 例")
    for name in df.columns:
        col = df[name]
        try:
            unique = col.nunique()
        except TypeError:  # セルにリストが入っている列
            unique = "-"
        example = col.dropna().iloc[0] if col.notna().any() else "（全て欠損）"
        notes = []
        if unique == 1:
            notes.append("値が1種類")
        if (isinstance(unique, int) and unique == len(df) > 20
                and not pd.api.types.is_float_dtype(col) and not str(example).startswith("[")):
            notes.append("全行で異なる（IDの可能性）")
        doubt = "" if name == target else columns.suspicion(name, col, columns.infer_kind(col))
        if doubt:
            notes.append({"code": "要確認: 区分なら変換時に --categorical", "id": "要確認: 識別番号なら変換時に --drop",
                          "dirty": "要確認: 数値に文字が混在。量なら文字を空欄に直す"}[doubt])
        if str(example).startswith("["):
            notes.append("ベクトル（変換時に長さをそろえて列に展開）")
        if name != target and target in df and isinstance(unique, int) and 1 < unique <= 50:
            # 目的変数をほぼ一意に決める列は、結果を先に知っている疑いがある
            pair = df[[name, target]].dropna()
            if 1 < pair[target].nunique() <= 20 and len(pair) > 50:
                purity = pair.groupby(name)[target].agg(lambda s: s.value_counts().iloc[0]).sum() / len(pair)
                if purity > 0.98 and purity > pair[target].value_counts(normalize=True).iloc[0] + 0.005:
                    notes.append(f"要確認: この列だけで目的変数が{purity:.0%}決まる（情報漏洩の疑い）")
        mark = " ★目的変数" if name == target else ""
        lines.append((bool(notes) or name == target, f"{name}{mark} | {col.dtype} | {col.isna().mean():.1%} | {unique} | {str(example)[:30]}"
              + (f" | {'、'.join(notes)}" if notes else "")))
    if len(lines) > MAX_COLUMNS:  # 目的変数と、注意がある列を優先して残す
        ranked = sorted(range(len(lines)), key=lambda i: (not lines[i][0], i))[:MAX_COLUMNS]
        lines, hidden = [lines[i] for i in sorted(ranked)], len(lines) - MAX_COLUMNS
        lines.append((False, f"（ほか{hidden}列は省略。注意がある列を優先して表示）"))
    print("\n".join(text for _, text in lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", nargs="?")
    parser.add_argument("--target", help="目的変数の列名")
    parser.add_argument("--sheet", help="Excelのシート名")
    parser.add_argument("--list", action="store_true", help="使える手法の一覧だけを表示")
    args = parser.parse_args()
    if args.list or not args.data:
        show_methods()
        return

    df, array, y = ds.load_any(args.data, args.sheet)
    task, series = None, False
    if df is not None:
        rows = len(df)
        print(f"表データ: {rows}行 × {df.shape[1]}列 / 重複行 {df.astype(str).duplicated().sum()}件")
        if args.target and args.target not in df:
            ds.fail(f"列 '{args.target}' がありません。列: {', '.join(map(str, df.columns))}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            describe_columns(df, args.target)
        y = df[args.target] if args.target else None
        if args.target and pd.api.types.is_numeric_dtype(y) and y.nunique() > 2:
            series = any(looks_like_time(df[name]) for name in df.columns if name != args.target)
    else:
        rows = len(array)
        print(f"配列データ: 形 {array.shape} / 型 {array.dtype}")
        if array.ndim == 1:
            print("1次元の系列です。lightgbm などでは、変換時に --window で「過去何点から予測するか」を指定します。")
            y, series = array, True

    if y is not None:
        task = ds.guess_task(y, windowed=array is not None and array.ndim == 1)
        s = pd.Series(y)
        print(f"\n推定した課題: {task}（目的変数の種類数 {s.nunique()}、欠損 {s.isna().sum()}件）")
        if task != "regression":
            share = s.value_counts(normalize=True)
            print("クラスの割合:", ", ".join(f"{k}={v:.1%}" for k, v in share.head(10).items()))
            if share.min() < 0.05:
                print("注意: 少数クラスが5%未満です。正解率だけで判断しないでください。")

    # 目的変数が、ほとんど重複しない文字列なら、分類ではなく文字列の変換とみなす
    texts = df is not None and y is not None and not pd.api.types.is_numeric_dtype(y) and y.nunique() > max(50, .2 * len(y))
    if texts:
        print("注意: 目的変数はほとんどが違う文字列で、分類には向きません。文字列の変換なら transformer を使います。")
    judged = [(spec, *judge(spec, task, rows, series)) for spec in ds.load_methods().values()]
    print("\n使えるかの判定（どれを薦めるかは recommend.py）:")
    for spec, verdict, reasons in sorted(judged, key=lambda item: item[1] != "適合"):
        if verdict in ("適合", "注意") and not texts:
            print(f"- [{verdict}] {spec['id']}" + (f": {'、'.join(reasons)}" if reasons else ""))
    rejected = [f"{spec['id']}（{'、'.join(reasons)}）" for spec, verdict, reasons in judged if verdict == "不適"]
    if rejected and not texts:
        print("- [不適]", "、".join(rejected))
    others = [f"{spec['id']}（{'・'.join(TASKS[t] for t in spec['tasks'])}）" for spec, verdict, _ in judged if verdict == "対象外"]
    print("- 予測ではなく、最適な決め方を求めるなら:", "、".join(spec["id"] for spec, verdict, _ in judged if verdict == "計算"))
    print("- 平均・分布・周期・2つのデータの違いなどを調べるなら: recommend.py goal=understand")
    print("- 文字列を別の文字列に変換するなら（入力と正解の組が必要）:", "、".join(spec["id"] for spec, verdict, _ in judged if verdict == "文字列"))
    if others:
        print("- 目的変数を使わない別目的の手法:" if task else "- 目的変数（予測したい列）を決めれば使える手法:", "、".join(others))


if __name__ == "__main__":
    main()
