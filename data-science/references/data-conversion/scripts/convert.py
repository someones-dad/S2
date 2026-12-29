"""入力データを、指定した手法が求める形（次元・ベクトルサイズ・型）に変換する。

変換先の形は、手法の method.json にある "input" で決まる。
  layout      tabular_2d  : (件数, 特徴量数)
              sequence_3d : (件数, 時点数, 特徴量数)
              series_2d   : (時点数, 系列数)。変換は series.py が行う
  categorical codes（0,1,2...の番号） / onehot（0/1の列に展開）
  missing     allow（NaNのまま） / impute（学習データの中央値で補う）
  scaling     none / standard（学習データの平均0・分散1にそろえる）

補完値・平均・カテゴリ一覧は学習データだけから決める（評価データの情報を混ぜないため）。

例: python convert.py data.csv --method lightgbm --target 解約 --out prepared
    python convert.py sales.csv --method lightgbm --target 売上 --time-col 日付 --window 14 --out prepared
    python convert.py new.csv --apply prepared/transform.json --out prepared_new
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
import series  # noqa: E402

SPLIT_NAMES = {0: "学習", 1: "検証", 2: "テスト"}
warnings_list: list[str] = []


def warn(message: str) -> None:
    warnings_list.append(message)


# ---------- 列の種類の判定 ----------

def as_vector(value):
    """セルの値がベクトル（リスト、または "[1, 2]" 形式の文字列）なら1次元配列を返す。"""
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if isinstance(value, (list, tuple, np.ndarray)):
        try:
            return np.asarray(value, dtype=float).ravel()
        except (ValueError, TypeError):
            return None
    return None


def to_number(col: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(col):
        return col.astype(float)
    if pd.api.types.is_numeric_dtype(col):
        return pd.Series(col.to_numpy(dtype=float, na_value=np.nan), index=col.index)
    # "1,234" のような桁区切りも数値として扱う
    return pd.to_numeric(col.astype("string").str.replace(",", "").str.strip(), errors="coerce").astype(float)


def to_datetime(col: pd.Series) -> pd.Series:
    if not pd.api.types.is_datetime64_any_dtype(col):
        text = (col.astype("string").str.replace(r"[年月]", "-", regex=True).str.replace("日", "", regex=False))
        col = pd.to_datetime(text, errors="coerce", format="mixed")
    return col.dt.tz_localize(None) if getattr(col.dt, "tz", None) is not None else col


def to_text(col: pd.Series) -> pd.Series:
    """カテゴリの表記をそろえる（欠損の有無で 1 が 1.0 に変わっても同じ値とみなす）。"""
    def norm(value):
        if isinstance(value, (float, np.floating)) and float(value).is_integer():
            return str(int(value))
        return str(value)
    return col.map(norm, na_action="ignore").astype(object).where(col.notna(), None)


def infer_kind(col: pd.Series) -> str:
    values = col.dropna()
    if values.empty:
        return "empty"
    if pd.api.types.is_datetime64_any_dtype(col):
        return "datetime"
    if pd.api.types.is_numeric_dtype(col):
        return "numeric"
    if as_vector(values.iloc[0]) is not None and all(as_vector(v) is not None for v in values):
        return "vector"
    text = values.astype(str).str.strip()
    # "0012" のような先頭ゼロは番号なので、数値にせずカテゴリとして残す
    if not text.str.match(r"^0\d+$").any() and to_number(values).notna().all():
        return "numeric"
    if text.str.match(r"^\d{4}[-/年.]\d{1,2}").all() and to_datetime(values).notna().all():
        return "datetime"
    if values.astype(str).nunique() > max(50, len(values) * 0.5):
        return "id_or_text"
    return "category"


# ---------- 列の変換（学習データで決めた値を保存し、新しいデータにも同じ変換をかける） ----------

class Encoder:
    """1行ごとの表を数値の行列にする。状態は全てJSONに保存できる。"""

    def __init__(self, spec: dict, columns: list[dict] | None = None, stats: dict | None = None):
        self.spec, self.columns, self.stats = spec, columns or [], stats or {}

    def fit(self, df: pd.DataFrame, train: np.ndarray, force_category: list[str], vector_size: int | None):
        for name in df.columns:
            kind = "category" if name in force_category else infer_kind(df[name])
            col, fit_col = df[name], df[name][train]
            if kind == "empty":
                warn(f"列「{name}」は全て欠損のため除外しました。")
                continue
            if kind == "id_or_text":
                warn(f"列「{name}」は値の種類が多く、IDか文章とみなして除外しました。"
                     f"使う場合は --categorical {name} を指定してください。")
                continue
            entry = {"name": name, "kind": kind}
            if kind != "vector" and fit_col.dropna().nunique() <= 1 and not (
                    self.spec["missing"] == "allow" and fit_col.isna().any() and fit_col.notna().any()):
                warn(f"列「{name}」は学習データ内で値が変わらないため除外しました。")
                continue
            if kind == "category":
                categories = sorted(to_text(fit_col).dropna().unique())
                if self.spec["categorical"] == "onehot" and len(categories) > 50:
                    warn(f"列「{name}」は{len(categories)}種類あるため、多い順に50種類だけを列に展開しました。")
                    categories = sorted(to_text(fit_col).value_counts().index[:50])
                entry["categories"] = categories
            elif kind == "datetime":
                parts = self._date_parts(to_datetime(col))
                entry["parts"] = [p for p in parts if parts[p][train].nunique() > 1]
            elif kind == "vector":
                lengths = [len(as_vector(v)) for v in fit_col.dropna()]
                entry["size"] = vector_size or max(lengths, default=1)
                if len(set(lengths)) > 1 or max(lengths, default=0) != entry["size"]:
                    warn(f"列「{name}」のベクトルは長さ{min(lengths)}〜{max(lengths)}です。"
                         f"長さ{entry['size']}にそろえました（長い分は切り捨て、不足分は欠損扱い）。")
            self.columns.append(entry)
        if not self.columns:
            ds.fail("使える特徴量が残りませんでした。警告と列の指定を確認してください。")
        raw, names, _ = self._expand(df)
        for j, name in enumerate(names):
            values = raw[train, j]
            values = values[np.isfinite(values)]
            std = float(values.std()) if values.size else 0.0
            self.stats[name] = {"median": float(np.median(values)) if values.size else 0.0,
                                "mean": float(values.mean()) if values.size else 0.0,
                                "std": std if std > 1e-12 else 1.0}
        return self

    @staticmethod
    def _date_parts(t: pd.Series) -> dict[str, pd.Series]:
        return {"年": t.dt.year, "月": t.dt.month, "日": t.dt.day, "曜日": t.dt.day_of_week,
                "時": t.dt.hour, "分": t.dt.minute}

    def _expand(self, df: pd.DataFrame):
        """列を展開した行列、特徴量名、種類（num / cat / flag）を返す。"""
        blocks, names, kinds = [], [], []
        for entry in self.columns:
            name, kind = entry["name"], entry["kind"]
            if name not in df:
                ds.fail(f"学習時にあった列「{name}」がデータにありません。")
            col = df[name]
            if kind == "numeric":
                number = to_number(col)
                broken = int((number.isna() & col.notna()).sum())
                if broken:
                    warn(f"列「{name}」の{broken}件は数値に直せず、欠損にしました。")
                block, new, kinds_new = number.to_numpy()[:, None], [name], ["num"]
            elif kind == "datetime":
                parts = self._date_parts(to_datetime(col))
                new = [f"{name}_{p}" for p in entry["parts"]]
                block = (np.column_stack([parts[p].to_numpy(dtype=float, na_value=np.nan) for p in entry["parts"]])
                         if new else np.empty((len(df), 0)))
                kinds_new = ["num"] * len(new)
            elif kind == "vector":
                size = entry["size"]
                block = np.full((len(df), size), np.nan)
                for i, value in enumerate(col):
                    vector = as_vector(value)
                    if vector is not None:
                        block[i, :min(size, len(vector))] = vector[:size]
                new, kinds_new = [f"{name}_{k}" for k in range(size)], ["num"] * size
            else:
                text = to_text(col)
                lookup = {c: i for i, c in enumerate(entry["categories"])}
                code = text.map(lookup).astype(float).to_numpy()
                unseen = int((np.isnan(code) & text.notna().to_numpy()).sum())
                if unseen and self.spec["categorical"] == "codes":
                    warn(f"列「{name}」の{unseen}件は学習データにないカテゴリのため、欠損として扱いました。")
                if self.spec["categorical"] == "onehot":
                    block = (code[:, None] == np.arange(len(lookup))[None, :]).astype(float)
                    new, kinds_new = [f"{name}={c}" for c in lookup], ["flag"] * len(lookup)
                else:
                    if self.spec["missing"] == "impute":
                        code = np.where(np.isnan(code), len(lookup), code)  # 欠損専用の番号
                    block, new, kinds_new = code[:, None], [name], ["cat"]
            blocks.append(block)
            names += new
            kinds += kinds_new
        matrix = np.hstack(blocks)
        matrix[~np.isfinite(matrix)] = np.nan
        return matrix, names, kinds

    def transform(self, df: pd.DataFrame):
        matrix, names, kinds = self._expand(df)
        for j, (name, kind) in enumerate(zip(names, kinds)):
            if kind != "num":
                continue
            stat = self.stats[name]
            if self.spec["missing"] == "impute":
                matrix[np.isnan(matrix[:, j]), j] = stat["median"]
            if self.spec["scaling"] == "standard":
                matrix[:, j] = (matrix[:, j] - stat["mean"]) / stat["std"]
        return matrix, names, kinds


# ---------- 件（サンプル）の組み立てと分割 ----------

def build_windows(df: pd.DataFrame, group_col: str | None, window: int, horizon: int, need_target: bool):
    """各サンプルが参照する行番号 (件数, 時点数) と、予測対象の行番号を返す。対象が未来なら -1。"""
    rows, targets = [], []
    positions = np.arange(len(df))
    groups = [positions] if group_col is None else [
        positions[idx] for idx in df.groupby(group_col, sort=False).indices.values()]
    for member in groups:
        for end in range(window - 1, len(member)):
            goal = end + horizon
            if goal < len(member):
                targets.append(member[goal])
            elif need_target:
                break
            else:
                targets.append(-1)
            rows.append(member[end - window + 1:end + 1])
    if not rows:
        ds.fail(f"データが短く、window={window}, horizon={horizon} の組を1件も作れません。")
    return np.array(rows), np.array(targets)


def make_split(n, how, y, task, order_key, groups, valid_size, test_size, seed):
    """0=学習, 1=検証, 2=テスト の配列を返す。"""
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    split = np.zeros(n, dtype=np.int8)
    if how == "time":
        ordered = np.sort(order_key)
        first = ordered[int(n * (1 - valid_size - test_size))]
        second = ordered[min(n - 1, int(n * (1 - test_size)))]
        split[order_key >= first] = 1  # 同じ時刻の行は同じ側に入れる
        split[order_key >= second] = 2
    elif how == "group":
        everything = np.arange(n)
        rest, test = next(GroupShuffleSplit(1, test_size=test_size, random_state=seed).split(everything, groups=groups))
        _, valid = next(GroupShuffleSplit(1, test_size=valid_size / (1 - test_size), random_state=seed)
                        .split(rest, groups=groups[rest]))
        split[test] = 2
        split[rest[valid]] = 1
    else:
        stratify = None
        if task != "regression":
            if np.unique(y, return_counts=True)[1].min() >= 5:
                stratify = y
            else:
                warn("5件未満のクラスがあるため、クラス比率をそろえずに分割しました。")
        everything = np.arange(n)
        rest, test = train_test_split(everything, test_size=test_size, random_state=seed, stratify=stratify)
        _, valid = train_test_split(rest, test_size=valid_size / (1 - test_size), random_state=seed,
                                    stratify=None if stratify is None else y[rest])
        split[test], split[valid] = 2, 1
    if min(np.bincount(split, minlength=3)) == 0:
        ds.fail("学習・検証・テストのいずれかが0件です。データを増やすか、分割方法を見直してください。")
    return split


def assemble(matrix, names, kinds, index, layout, group_col):
    """行の行列とサンプルの行番号から、手法が求める次元の配列を作る。"""
    if index.ndim == 1:
        return matrix[index], names, [n for n, k in zip(names, kinds) if k == "cat"]
    cube = matrix[index]  # (件数, 時点数, 特徴量数)
    if layout == "sequence_3d":
        return cube, names, [n for n, k in zip(names, kinds) if k == "cat"]
    # 2次元しか受け取らない手法には、時点を横に並べて1本のベクトルにする
    steps = index.shape[1]
    columns, flat_names, categorical = [], [], []
    for lag in range(steps - 1, -1, -1):
        for j, (name, kind) in enumerate(zip(names, kinds)):
            constant = group_col is not None and (name == group_col or name.startswith(f"{group_col}="))
            if constant and lag > 0:
                continue  # グループ名はどの時点でも同じなので1回だけ入れる
            label = name if constant else f"{name}（{lag}つ前）" if lag else f"{name}（最新）"
            columns.append(cube[:, steps - 1 - lag, j])
            flat_names.append(label)
            if kind == "cat":
                categorical.append(label)
    return np.column_stack(columns), flat_names, categorical


def check_contract(X, spec, n):
    """手法の入力仕様を満たすことを、保存前に確かめる。"""
    expected = {"tabular_2d": 2, "sequence_3d": 3}[spec["layout"]]
    problems = []
    if X.ndim != expected:
        problems.append(f"次元が{X.ndim}（必要 {expected}）")
    if len(X) != n:
        problems.append(f"件数が{len(X)}（必要 {n}）")
    if spec["missing"] == "impute" and np.isnan(X).any():
        problems.append("欠損が残っている")
    if problems:
        ds.fail("変換結果が手法の仕様を満たしません: " + "、".join(problems))


# ---------- 入力をそろえる ----------

def array_to_frame(array, layout, window):
    """配列を「1行ごとの表」に直す。3次元の系列を求める手法なら、時点を行に開いて行番号で束ねる。"""
    if array.ndim == 0 or array.dtype.kind not in "biuf":
        ds.fail(f"数値の配列が必要です（形 {array.shape}、型 {array.dtype}）。")
    if array.ndim == 1:
        if not window:
            ds.fail("1次元の系列には --window（過去何点を使うか）が必要です。")
        return pd.DataFrame({"値": array}), None
    if layout == "sequence_3d" and array.ndim == 3:
        n, steps, width = array.shape
        frame = pd.DataFrame(array.reshape(n * steps, width), columns=[f"f{j}" for j in range(width)])
        return frame, np.arange(n * steps).reshape(n, steps)
    if layout == "sequence_3d" and array.ndim != 2:
        ds.fail(f"系列を扱う手法には (件数, 時点数, 特徴量数) の配列が必要です（入力 {array.shape}）。")
    if array.ndim == 2:
        names = [f"f{j}" for j in range(array.shape[1])]
    else:  # 画像など: (件数, 縦, 横, ...) を1件1本のベクトルに平らにする
        names = ["f" + "_".join(map(str, pos)) for pos in np.ndindex(array.shape[1:])]
    return pd.DataFrame(array.reshape(len(array), -1), columns=names), None


def convert(args) -> dict:
    state = json.loads(Path(args.apply).read_text(encoding="utf-8")) if args.apply else None
    if state:
        options, spec, method_id = state["options"], state["input"], state["method"]
    else:
        if not args.method:
            ds.fail("--method を指定してください（一覧: scripts/profile_data.py --list）。")
        method = ds.get_method(args.method)
        spec, method_id = method["input"], method["id"]
        if spec is None:
            ds.fail(f"{method_id} に変換は要りません。元の表を、同手法のプログラムにそのまま渡してください（使い方は、同手法の REFERENCE.md）。")
        if spec["layout"] == "series_2d":
            return series.convert(args, spec, warnings_list, to_datetime, to_number, infer_kind)
        if args.freq or args.aggregate:
            ds.fail("--freq と --aggregate は、時系列をそのまま扱う手法（holt-winters / arima / sarima）だけで使えます。")
        options = {k: getattr(args, k) for k in ("target", "time_col", "group_col", "window", "horizon")}
        if not method["requires_target"]:  # グループ分けや異常検知など、正解を使わない手法
            if args.window:
                ds.fail(f"{method_id} では --window を使えません。先に期間ごとの平均などへ集計してください。")
            if args.target:
                warn(f"{method_id} は正解を使わない手法のため、「{args.target}」を特徴量から外しました。")
                args.drop = [*args.drop, args.target]
            options["target"] = args.target = None

    supervised = ds.get_method(method_id)["requires_target"]

    df, array, y_array = ds.load_any(args.data, args.sheet)
    before = f"{df.shape}（行, 列）" if df is not None else f"{array.shape}"
    index, layout = None, spec["layout"]
    if df is None:
        if array.ndim == 1 and not supervised:
            ds.fail("1次元の系列は、この手法では扱えません。期間ごとに集計した表にしてください。")
        df, index = array_to_frame(array, layout, options["window"])
        if array.ndim == 1:
            options["target"] = "値"
        if args.target_file:
            y_array = np.load(args.target_file, allow_pickle=False)
        if not supervised:
            y_array = None
        if y_array is not None:
            n_items = len(array)
            if np.shape(y_array) != (n_items,):
                ds.fail(f"目的変数の形 {np.shape(y_array)} が件数 {n_items} と合いません。")
    df.columns = [str(c) for c in df.columns]
    if df.columns.duplicated().any():
        ds.fail(f"同じ名前の列があります: {', '.join(df.columns[df.columns.duplicated()])}")
    target, time_col, group_col = options["target"], options["time_col"], options["group_col"]
    window, horizon = options["window"], options["horizon"]
    for name in filter(None, [target if not state or window else None, time_col, group_col, *args.drop, *args.categorical]):
        if name not in df:
            ds.fail(f"列「{name}」がありません。列: {', '.join(df.columns[:30])}")
    if supervised and not state and target is None and y_array is None:
        ds.fail("--target（配列なら --target-file）で目的変数を指定してください。")

    # 元の行番号を残しておき、予測結果を元データに戻せるようにする
    df = df.reset_index(drop=True)
    source_row = np.arange(len(df))
    if time_col:
        times = to_datetime(df[time_col]) if infer_kind(df[time_col]) != "numeric" else to_number(df[time_col])
        if times.isna().any():
            ds.fail(f"時刻の列「{time_col}」に、欠損か読めない値が{int(times.isna().sum())}件あります。")
        order = np.argsort(times.to_numpy(), kind="stable")
        df, source_row = df.iloc[order].reset_index(drop=True), order
        time_rank = pd.Series(times.to_numpy()[order]).rank(method="dense").to_numpy()
        if window:
            keys = pd.DataFrame({"t": time_rank, "g": df[group_col] if group_col else 0})
            if keys.duplicated().any():
                ds.fail("同じ時刻の行が複数あります。店舗や装置などの単位を --group-col で指定するか、先に集計してください。")
    else:
        time_rank = np.arange(len(df), dtype=float)

    # サンプルと目的変数
    if window:
        if index is not None or (array is not None and array.ndim > 1):
            ds.fail("--window は、1行=1時点の表か1次元の系列に使います。")
        index, goal = build_windows(df, group_col, window, horizon, need_target=state is None)
        labels = df[target].reindex(goal).reset_index(drop=True)
        order_key = time_rank[np.maximum(goal, 0)]
        sample_row = source_row[index[:, -1]]
    else:
        if index is None:
            index = np.arange(len(df))
            labels = df[target] if target and target in df else (None if y_array is None else pd.Series(y_array))
            order_key, sample_row = time_rank, source_row
        else:
            labels = None if y_array is None else pd.Series(y_array)
            order_key = sample_row = np.arange(len(index))
    if not state and supervised:
        known = labels.notna().to_numpy()
        if not known.all():
            warn(f"目的変数が欠損している{int((~known).sum())}件を除外しました。")
            index, labels = index[known], labels[known].reset_index(drop=True)
            order_key, sample_row = order_key[known], sample_row[known]
    if not state and len(index) < 20:
        ds.fail(f"使えるデータが{len(index)}件しかなく、解析できません（最低20件）。")

    # 目的変数を数値にする
    if state:
        task, classes = state["task"], state["classes"]
    elif not supervised:
        task, classes = ds.get_method(method_id)["tasks"][0], None
    else:
        task = ds.guess_task(labels, bool(window)) if args.task == "auto" else args.task
        classes = None if task == "regression" else (
            sorted(labels.unique().tolist()) if pd.api.types.is_numeric_dtype(labels)
            else sorted(to_text(labels).unique()))
        if classes is not None:
            classes = [to_text(pd.Series([c])).iloc[0] for c in classes]
            if len(classes) < 2:
                ds.fail("目的変数が1種類しかなく、分類できません。")
            if task == "binary" and len(classes) != 2:
                ds.fail(f"binary には2種類の値が必要です（実際は{len(classes)}種類）。")
    y = None
    if labels is not None:
        y = (to_number(labels).to_numpy() if task == "regression"
             else to_text(labels).map({c: i for i, c in enumerate(classes)}).astype(float).to_numpy())
        if not state and np.isnan(y).any():
            ds.fail("目的変数に数値へ直せない値があります。分類なら --task multiclass を指定してください。")

    # 分割してから、学習データだけで変換方法を決める
    if state:
        split, encoder = None, Encoder(spec, state["columns"], state["stats"])
    elif not supervised:
        # 正解がなく評価用に分ける必要がないため、全件から変換方法を決める
        split, how = None, None
        excluded = {*args.drop, *filter(None, [time_col, group_col])}
        for name in df.columns.difference(list(excluded), sort=False):
            if name not in args.categorical and infer_kind(df[name]) == "datetime":
                excluded.add(name)  # 年月日に分けると、似た日付どうしが近いとみなされ結果がゆがむ
                warn(f"列「{name}」は日時のため除外しました。使う場合は経過日数などの数値に直してください。")
        encoder = Encoder(spec).fit(df.drop(columns=list(excluded)), np.isin(np.arange(len(df)), index),
                                    args.categorical, args.vector_size)
    else:
        how = args.split
        if how == "auto":
            how = "time" if (time_col or window) else "group" if group_col else "random"
        if how == "group" and not group_col:
            ds.fail("--split group には --group-col が必要です。")
        if how == "group" and window:
            ds.fail("--window と --split group は同時に使えません（時間順に分割します）。")
        split = make_split(len(index), how, y, task, order_key,
                           df[group_col].astype(str).to_numpy()[index] if how == "group" else None,
                           args.valid_size, args.test_size, args.seed)
        if how != "time" and task != "regression" and len(np.unique(y[split == 0])) < len(classes):
            warn("学習データに含まれないクラスがあります。")
        excluded = set(args.drop)
        if target and not window:
            excluded.add(target)       # 答えそのものは特徴量に入れない
        if time_col and window:
            excluded.add(time_col)     # 並べ替えにだけ使う
        if group_col and how == "group":
            excluded.add(group_col)    # 評価側には未知のグループしか現れない
        train_rows = np.zeros(len(df), dtype=bool)
        train_rows[np.unique(index[split == 0])] = True
        encoder = Encoder(spec).fit(df.drop(columns=list(excluded)), train_rows, args.categorical, args.vector_size)

    matrix, names, kinds = encoder.transform(df)
    X, feature_names, categorical = assemble(matrix, names, kinds, index, layout, group_col)
    X = X.astype(spec["dtype"])
    check_contract(X, spec, len(index))

    # 保存
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("y.npy", "split.npy", "baseline_last.npy"):
        (out / stale).unlink(missing_ok=True)  # 前回の結果と混ざらないようにする
    np.save(out / "X.npy", X)
    np.save(out / "row_index.npy", sample_row)
    if y is not None:
        np.save(out / "y.npy", y if task == "regression" or np.isnan(y).any() else y.astype(np.int64))
    if split is not None:
        np.save(out / "split.npy", split)
    if window and task == "regression":
        np.save(out / "baseline_last.npy", to_number(df[target]).to_numpy()[index[:, -1]])
    meta = {"method": method_id, "source": Path(args.data).name, "task": task, "classes": classes, "target": target,
            "shape_before": before, "shape": list(X.shape), "layout": layout, "feature_names": feature_names,
            "categorical_features": categorical, "warnings": warnings_list,
            "category_labels": {c["name"]: c["categories"] for c in encoder.columns if c["kind"] == "category"},
            "split_method": None if state else how, "window": window, "horizon": horizon if window else None}
    transform = {"method": method_id, "input": spec, "options": options, "task": task, "classes": classes,
                 "columns": encoder.columns, "stats": encoder.stats, "feature_names": feature_names}
    for name, content in (("meta.json", meta), ("transform.json", transform)):
        (out / name).write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")

    axes = {"tabular_2d": "件数, 特徴量数", "sequence_3d": "件数, 時点数, 特徴量数"}[layout]
    print(f"変換前: {before}")
    print(f"変換後: {X.shape}（{axes}）/ 型 {X.dtype} / 手法 {method_id}")
    if window:
        print(f"1件の作り方: 過去{window}時点から、{horizon}時点先の「{target}」を予測")
    print(f"課題: {task}" + (f" / クラス {classes[:10]}" if classes else ""))
    kinds_ja = {"numeric": "数値", "category": "カテゴリ", "datetime": "日時", "vector": "ベクトル"}
    counts = pd.Series([kinds_ja[c["kind"]] for c in encoder.columns]).value_counts()
    print("使った列:", "、".join(f"{k}{v}" for k, v in counts.items()))
    if split is not None:
        print(f"分割（{how}）:", " / ".join(f"{SPLIT_NAMES[k]} {int((split == k).sum())}件" for k in SPLIT_NAMES))
    for message in warnings_list[:10]:
        print("警告:", message)
    if len(warnings_list) > 10:
        print(f"警告: ほか{len(warnings_list) - 10}件（全文は meta.json の warnings）")
    print("保存先:", out.resolve())
    return meta


def main(argv=None) -> None:
    csv_list = lambda s: [v.strip() for v in s.split(",") if v.strip()]  # noqa: E731
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", help="csv, tsv, xlsx, parquet, json, jsonl, npy, npz")
    p.add_argument("--out", required=True, help="変換結果を保存するフォルダ")
    p.add_argument("--method", help="渡す先の手法のid")
    p.add_argument("--target", help="目的変数の列名")
    p.add_argument("--target-file", help="配列データの目的変数(.npy)")
    p.add_argument("--task", choices=["auto", "regression", "binary", "multiclass"], default="auto")
    p.add_argument("--drop", type=csv_list, default=[], help="使わない列（カンマ区切り）")
    p.add_argument("--categorical", type=csv_list, default=[], help="カテゴリとして扱う列（カンマ区切り）")
    p.add_argument("--time-col", help="時刻の列。指定すると時間順に分割する")
    p.add_argument("--group-col", help="顧客・店舗・装置など、同じ対象を表す列")
    p.add_argument("--window", type=int, help="過去何時点を1件にまとめるか")
    p.add_argument("--horizon", type=int, default=1, help="何時点先を予測するか")
    p.add_argument("--freq", choices=list(series.FREQ), help="時系列の手法で、行をまとめる単位")
    p.add_argument("--aggregate", choices=["sum", "mean"], help="--freq でまとめるときの計算")
    p.add_argument("--vector-size", type=int, help="セル内のベクトルをそろえる長さ")
    p.add_argument("--split", choices=["auto", "random", "time", "group"], default="auto")
    p.add_argument("--valid-size", type=float, default=0.2)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sheet", help="Excelのシート名")
    p.add_argument("--apply", help="学習時の transform.json。新しいデータに同じ変換をかける")
    args = p.parse_args(argv)
    if (args.window is not None and args.window < 1) or args.horizon < 1:
        ds.fail("--window と --horizon は1以上にしてください。")
    if args.vector_size is not None and args.vector_size < 1:
        ds.fail("--vector-size は1以上にしてください。")
    if not (0 < args.valid_size and 0 < args.test_size and args.valid_size + args.test_size < 1):
        ds.fail("--valid-size と --test-size は正の値で、合計を1未満にしてください。")
    convert(args)


if __name__ == "__main__":
    main()
