"""時系列を、等間隔の (時点数, 系列数) の行列にする。convert.py から呼ばれる。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import ds_common as ds

FREQ = {"hour": "h", "day": "D", "week": "W", "month": "M"}
DAY = 86400


def label(time: dict, positions) -> list:
    """等間隔の番号を、日時（または元の数値）に戻す。"""
    positions = np.asarray(positions)
    if time["unit"] == "number":
        values = time["start"] + positions * time["step"]
        return [int(v) if float(v).is_integer() else float(v) for v in values]
    start = pd.Timestamp(time["start"])
    if time["unit"] == "month":
        anchor = start.replace(day=1)
        out = [anchor + pd.DateOffset(months=int(p) * time["step"]) for p in positions]
        out = [t + pd.offsets.MonthEnd(0) for t in out] if time["month_end"] else [t.replace(day=start.day) for t in out]
    elif time["unit"] == "business":
        out = [pd.Timestamp(d) for d in np.busday_offset(np.datetime64(start, "D"), positions)]
    else:
        out = [start + pd.Timedelta(seconds=time["step"] * int(p)) for p in positions]
    return [t.strftime("%Y-%m-%d" if t == t.normalize() else "%Y-%m-%d %H:%M:%S") for t in out]


def place(times: pd.Series):
    """時刻の間隔を見つけ、(各行の番号, 間隔の記録, 1周期の時点数の目安) を返す。"""
    unique = pd.Series(np.sort(times.unique()))
    if len(unique) < 2:
        ds.fail("時刻が1種類しかなく、時系列として扱えません。")
    if pd.api.types.is_numeric_dtype(unique):
        step = float(unique.diff().dropna().mode().iloc[0])
        position, time, season = (times - unique[0]) / step, dict(unit="number", start=float(unique[0]), step=step), None
    else:
        month_end = bool(unique.dt.is_month_end.all())
        same_day = unique.dt.day.nunique() == 1 and unique.dt.time.nunique() == 1 and unique[0].day <= 28
        if (month_end or same_day) and unique.diff().min().days >= 28:
            months = lambda t: (t.dt.year - unique[0].year) * 12 + t.dt.month - unique[0].month  # noqa: E731
            step = int(np.gcd.reduce(months(unique).to_numpy()))
            position = months(times) / step
            time, season = dict(unit="month", start=str(unique[0]), step=step, month_end=month_end), 12 // step
        else:
            step = unique.diff().dropna().mode().iloc[0].total_seconds()
            weekdays_only = step == DAY and len(unique) >= 10 and not (unique.dt.day_of_week >= 5).any()
            if weekdays_only and (unique == unique.dt.normalize()).all():
                position = pd.Series(np.busday_count(np.datetime64(unique[0], "D"), times.to_numpy().astype("datetime64[D]")), times.index)
                time, season = dict(unit="business", start=str(unique[0]), step=1), 5
            else:
                position = (times - unique[0]).dt.total_seconds() / step
                time = dict(unit="second", start=str(unique[0]), step=step)
                season = 7 if step == DAY else 52 if step == 7 * DAY else DAY / step
    rounded = position.round()
    if ((position - rounded).abs() > 1e-6).any():
        ds.fail("時刻の間隔がそろっていません。--freq day（hour / week / month）と --aggregate sum（または mean）で集計してください。")
    season = int(season) if season and float(season).is_integer() and 2 <= season <= 400 else None
    return rounded.astype(int).to_numpy(), time, season


def convert(args, spec: dict, warnings: list[str], to_datetime, to_number, infer_kind) -> dict:
    if args.window or args.target_file or args.apply:
        ds.fail(f"{args.method} では --window, --target-file, --apply を使いません。"
                "新しいデータを加えて予測し直すときは、全期間のデータで変換と解析をやり直してください。")
    if bool(args.freq) != bool(args.aggregate):
        ds.fail("--freq と --aggregate は、両方を指定してください。")
    df, array, _ = ds.load_any(args.data, args.sheet)
    if df is None:
        if array.ndim > 2 or array.dtype.kind not in "biuf":
            ds.fail(f"数値の (時点数,) か (時点数, 系列数) の配列が必要です（形 {array.shape}、型 {array.dtype}）。")
        before, X = f"{array.shape}", array.astype(float).reshape(len(array), -1)
        names = ["値"] if array.ndim == 1 else [f"系列{j + 1}" for j in range(X.shape[1])]
        time, season, target = dict(unit="number", start=0.0, step=1.0), None, None
        warnings.append("時刻の情報がないため、周期は自動で決まりません。周期があれば、解析時に --season で指定してください。")
    else:
        df.columns = [str(c) for c in df.columns]
        before, target = f"{df.shape}（行, 列）", args.target
        for option, name in (("--target", target), ("--time-col", args.time_col)):
            if not name:
                ds.fail(f"{option} を指定してください（{args.method} には、予測する列と時刻の列が必要です）。")
        for name in filter(None, (target, args.time_col, args.group_col)):
            if name not in df:
                ds.fail(f"列「{name}」がありません。列: {', '.join(df.columns[:30])}")
        numeric = infer_kind(df[args.time_col]) == "numeric"
        years = to_number(df[args.time_col]) if numeric else None
        if numeric and years.between(190001, 210012).all() and (years % 100).between(1, 12).all():  # 202504 の形の年月
            times = pd.to_datetime(years.astype(int).astype(str), format="%Y%m")
        elif numeric and years.between(19000101, 21001231).all():  # 20250401 の形の日付
            times = pd.to_datetime(years.astype(int).astype(str), format="%Y%m%d", errors="coerce")
        else:
            times = years if numeric else to_datetime(df[args.time_col])
        if times.isna().any():
            ds.fail(f"時刻の列「{args.time_col}」に、欠損か読めない値が{int(times.isna().sum())}件あります。")
        value = to_number(df[target])
        broken = int((value.isna() & df[target].notna()).sum())
        if broken:
            warnings.append(f"「{target}」の{broken}件は数値に直せず、欠損にしました。")
        if value.notna().sum() == 0:
            ds.fail(f"「{target}」に数値がありません。")
        group = df[args.group_col].astype(str) if args.group_col else pd.Series(str(target), df.index)
        if args.freq:
            if not pd.api.types.is_datetime64_any_dtype(times):
                ds.fail("--freq は、時刻の列が日時のときだけ使えます。")
            period, first, last = times.dt.to_period(FREQ[args.freq]), times.min(), times.max()
            merged = period.nunique() < times.nunique() or args.freq in ("week", "month")
            rows = pd.DataFrame({"t": period, "g": group, "v": value})
            # 週や月の途中で始まる・終わる期間は、合計が小さく出て予測をゆがめるため外す
            if merged and args.freq in ("week", "month") and times.dt.normalize().nunique() > period.nunique():
                begin, end = period.min(), period.max()
                cut = [p for p, partial in ((begin, first.normalize() > begin.start_time),
                                            (end, last.normalize() < end.end_time.normalize())) if partial]
                if cut:
                    rows = rows[~rows["t"].isin(cut)]
                    warnings.append(f"途中までしかデータがない期間（{'、'.join(map(str, cut))}）を除きました。")
            table = rows.groupby(["t", "g"])["v"].agg(lambda s: getattr(s, args.aggregate)(**({"min_count": 1} if args.aggregate == "sum" else {}))).unstack("g")
            if table.empty:
                ds.fail("集計すると、1期間も残りませんでした。--freq を細かくしてください。")
            table = table.reindex(pd.period_range(table.index.min(), table.index.max(), freq=FREQ[args.freq]))
            if args.aggregate == "sum" and table.isna().any().any():
                holes = int(table.isna().sum().sum())
                warnings.append(f"記録のない{holes}か所を0として合計しました。休業日などで値がないなら --aggregate mean を検討してください。")
                table = table.fillna(0.0)
            times = pd.Series(table.index.start_time)
            position, time, season = place(times)
            names, X = [str(c) for c in table.columns], np.full((position.max() + 1, table.shape[1]), np.nan)
            X[position] = table.to_numpy()
        else:
            position, time, season = place(times)
            if pd.DataFrame({"t": position, "g": group.to_numpy()}).duplicated().any():
                ds.fail("同じ時刻の行が複数あります。店舗などの単位を --group-col で指定するか、"
                        "--freq day --aggregate sum のように集計してください。")
            names = list(dict.fromkeys(group))
            X = np.full((position.max() + 1, len(names)), np.nan)
            X[position, pd.Categorical(group, categories=names).codes] = value.to_numpy()
    X[~np.isfinite(X)] = np.nan
    enough = np.isfinite(X).sum(axis=0) >= 20
    if not enough.any():
        ds.fail(f"値のある時点が最大{int(np.isfinite(X).sum(axis=0).max())}しかなく、解析できません（最低20時点）。")
    if not enough.all():
        short = [n for n, ok in zip(names, enough) if not ok]
        warnings.append(f"値のある時点が20未満の{len(short)}系列を除きました: {'、'.join(short[:5])}")
        X, names = X[:, enough], [n for n, ok in zip(names, enough) if ok]
    seen = np.isfinite(X)
    inner = sum(int((~seen[s.argmax():, j]).sum()) for j, s in enumerate(seen.T))
    if inner:
        warnings.append(f"抜けている時点が{inner}か所あります。欠損のまま渡し、その時点は飛ばして計算します。")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("y.npy", "split.npy", "baseline_last.npy", "transform.json"):
        (out / stale).unlink(missing_ok=True)
    np.save(out / "X.npy", X.astype(spec["dtype"]))
    np.save(out / "row_index.npy", np.arange(len(X)))
    meta = {"method": args.method, "source": Path(args.data).name, "task": "forecast", "classes": None, "target": target,
            "shape_before": before, "shape": list(X.shape), "layout": spec["layout"], "feature_names": names,
            "warnings": warnings, "split_method": None, "time": time, "season": season}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    ends = label(time, [0, len(X) - 1])
    print(f"変換前: {before}")
    print(f"変換後: {X.shape}（時点数, 系列数）/ 型 {spec['dtype']} / 手法 {args.method}")
    print(f"期間: {ends[0]} 〜 {ends[1]} / 周期の目安: {f'{season}時点' if season else 'なし'}")
    for message in warnings:
        print("警告:", message)
    print("保存先:", out.resolve())
    return meta
