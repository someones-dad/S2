"""データの性質を調べる手法（平均、分布、時系列の性質など）で共有する、読み込み・結果の表示・レポート。

各手法の analyze.py は、元の表を直接読む（convert.py は通さない）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import ds_common as ds
import evaluation as ev

import numpy as np
import pandas as pd


def names(text: str) -> list[str]:
    return [v.strip() for v in text.split(",") if v.strip()]


def floats(text: str) -> list[float]:
    try:
        return [float(v) for v in text.split(",") if v.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError("数字をカンマ区切りで指定してください") from None


class Study:
    """1回の分析。引数を読み、データを用意し、最後に判定・レポート・JSONを書く。"""

    def __init__(self, doc: str, title: str, options=None, series=False):
        p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
        p.add_argument("data", help="csv, tsv, xlsx, parquet, json, jsonl, npy")
        p.add_argument("--column", help="調べる列。数値の列が1つだけなら省略できる")
        p.add_argument("--where", help="行を絞る（例: 店舗=渋谷店）")
        p.add_argument("--sheet", help="Excelのシート名")
        p.add_argument("--out", required=True, help="結果を保存するフォルダ")
        p.add_argument("--seed", type=int, default=0)
        if series:
            p.add_argument("--time-col", help="日時の列。指定すると、その順に並べる")
        if options:
            options(p)
        self.args = a = p.parse_args()
        self.title, self.notes, self.settings, self.result = title, [], {}, {}
        self.rng, self.out = np.random.default_rng(a.seed), Path(a.out)
        self.df = self.read(a.data)
        self.out.mkdir(parents=True, exist_ok=True)
        self.report = ev.Report(self.out, title, {"warnings": [], "classes": None, "task": "describe", "target": None,
                                                  "source": Path(a.data).name})
        self.plt = self.report.plt

    # ---------- 読み込み ----------

    def read(self, path) -> pd.DataFrame:
        df, array, _ = ds.load_any(path, self.args.sheet)
        if df is None:
            if array.ndim > 2 or array.dtype.kind not in "biuf":
                ds.fail(f"1次元か2次元の数値の配列が必要です（形 {array.shape}）。")
            array = array.reshape(len(array), -1)
            df = pd.DataFrame(array, columns=["値"] if array.shape[1] == 1 else [f"f{j}" for j in range(array.shape[1])])
        df.columns = [str(c) for c in df.columns]
        if self.args.where:
            name, separator, value = self.args.where.partition("=")
            if not separator or name not in df:
                ds.fail(f"--where は「列=値」の形で指定してください。列: {', '.join(df.columns[:30])}")
            df = df[df[name].astype(str) == value]
            if df.empty:
                ds.fail(f"「{name}」が「{value}」の行はありません。")
        return df.reset_index(drop=True)

    def need(self, name: str) -> str:
        if name not in self.df:
            ds.fail(f"列「{name}」がありません。列: {', '.join(self.df.columns[:30])}")
        return name

    def number(self, name: str) -> pd.Series:
        """列を数値にする。「1,234」も読む。数値に直せない値は欠損にして伝える。"""
        col = self.df[self.need(name)]
        if not pd.api.types.is_numeric_dtype(col):
            text = col.astype("string").str.replace(",", "").str.strip()
            value = pd.to_numeric(text, errors="coerce")
            if value.notna().sum() < .5 * max(1, col.notna().sum()):
                ds.fail(f"列「{name}」は数値ではありません。")
            broken = int((value.isna() & col.notna()).sum())
            if broken:
                self.notes.append(f"「{name}」の{broken}件は数値に直せず、除きました。")
            col = value
        return col.astype(float).replace([np.inf, -np.inf], np.nan)

    def pick(self) -> str:
        if self.args.column:
            return self.need(self.args.column)
        found = [c for c in self.df.select_dtypes("number").columns if self.df[c].notna().any()]
        if len(found) != 1:
            ds.fail(f"--column で調べる列を指定してください。数値の列: {', '.join(found[:30]) or 'なし'}")
        return found[0]

    def values(self, least=8, spread=True) -> np.ndarray:
        """調べる列の値（欠損を除く）。"""
        self.name = self.pick()
        x = self.number(self.name)
        lost = int(x.isna().sum())
        if lost:
            self.notes.append(f"欠損の{lost}件（{lost / len(x):.0%}）を除きました。欠損に偏りがあると、結果も偏ります。")
        x = x.dropna().to_numpy()
        if len(x) < least:
            ds.fail(f"使える値が{len(x)}件しかありません（最低{least}件）。")
        if spread and np.ptp(x) == 0:
            ds.fail(f"「{self.name}」は全て同じ値（{x[0]:g}）で、ばらつきがありません。")
        self.size = f"{self.name}・{len(x):,}件"
        return x

    def groups(self, by: str, least=5) -> dict[str, np.ndarray]:
        """--by の列で分けた値。件数の多い順に12個まで。"""
        x, key = self.number(self.name), self.df[self.need(by)].astype(str)
        found = {k: v.dropna().to_numpy() for k, v in x.groupby(key)}
        kept = {k: v for k, v in found.items() if len(v) >= least}
        if len(kept) < len(found):
            self.notes.append(f"{least}件に満たない{len(found) - len(kept)}グループは除きました。")
        if not kept:
            ds.fail(f"「{by}」で分けると、{least}件以上あるグループがありません。")
        if len(kept) > 12:
            self.notes.append(f"グループが{len(kept)}個あるため、件数の多い12個だけを示しました。")
        return dict(sorted(kept.items(), key=lambda item: -len(item[1]))[:12])

    def line(self, least=30) -> tuple[np.ndarray, list]:
        """時系列の値と、各時点の名前。日時の順に並べ、欠損は前後から補う。"""
        self.name, order = self.pick(), None
        x = self.number(self.name)
        label = list(range(1, len(x) + 1))
        if self.args.time_col:
            raw = self.df[self.need(self.args.time_col)]
            text = raw.astype(str).str.replace(r"[年月]", "-", regex=True).str.rstrip("日-")
            when = pd.to_numeric(raw) if pd.api.types.is_numeric_dtype(raw) else pd.to_datetime(text, errors="coerce", format="mixed")
            if when.isna().any():
                ds.fail(f"日時の列「{self.args.time_col}」に、読めない値が{int(when.isna().sum())}件あります。")
            if when.duplicated().any():
                ds.fail("同じ日時の行が複数あります。--where 店舗=渋谷店 のように1系列に絞るか、先に合計してください。")
            order = np.argsort(when.to_numpy())
            x, when = x.iloc[order].reset_index(drop=True), when.iloc[order].reset_index(drop=True)
            gap = when.diff().dropna()
            if len(gap) and gap.max() > 1.5 * gap.median() and gap.nunique() > 4:
                self.notes.append("時点の間隔がそろっていません。抜けた時点があると、周期や変化の結果がずれます。")
            label = [str(v)[:10] if hasattr(v, "year") else f"{v:g}" for v in when]
        else:
            self.notes.append("行の順を時間の順とみなしました。違う場合は --time-col で日時の列を指定してください。")
        lost = int(x.isna().sum())
        if lost > .3 * len(x):
            ds.fail(f"欠損が{lost / len(x):.0%}あり、時系列として調べられません。")
        if lost:
            self.notes.append(f"欠損の{lost}時点は、前後の値から直線で補いました。")
        x = x.interpolate(limit_direction="both").to_numpy()
        if len(x) < least:
            ds.fail(f"{len(x)}時点しかありません（最低{least}時点）。")
        if np.ptp(x) == 0:
            ds.fail(f"「{self.name}」は全て同じ値で、調べられません。")
        self.size = f"{self.name}・{len(x):,}時点"
        return x, label

    def two(self, least=20) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
        """比べる2つの表（基準, 相手）と、その名前。"""
        a = self.args
        if a.compare:
            base, other = self.df, self.read(a.compare)
            title = Path(a.data).stem, Path(a.compare).stem
            title = title if title[0] != title[1] else ("基準", "相手")
        elif a.by:
            key = self.df[self.need(a.by)].astype(str)
            kinds = list(key.value_counts().index)
            first = a.base or kinds[0]
            if first not in kinds:
                ds.fail(f"「{a.by}」に「{first}」はありません。値: {', '.join(kinds[:20])}")
            rest = [k for k in kinds if k != first]
            second = a.target or (rest[0] if len(rest) == 1 else None)
            if second is None or second not in rest:
                ds.fail(f"--base と --target で、「{a.by}」のどの2つを比べるかを指定してください。値: {', '.join(kinds[:20])}")
            rows = self.df.drop(columns=[a.by])
            base, other, title = rows[key == first], rows[key == second], (first, second)
        else:
            ds.fail("比べる相手を、--compare 別のファイル か --by 列名 で指定してください。")
        for frame, name in ((base, title[0]), (other, title[1])):
            if len(frame) < least:
                ds.fail(f"「{name}」は{len(frame)}件しかありません（最低{least}件）。")
        wanted = names(a.column) if a.column else [c for c in base.columns if c in other.columns]
        for name in wanted:
            if name not in base or name not in other:
                ds.fail(f"列「{name}」が両方の表にはありません。")
        self.size = f"{title[0]} {len(base):,}件 / {title[1]} {len(other):,}件"
        return base[wanted].copy(), other[wanted].copy(), *title

    # ---------- 結果 ----------

    def finish(self, verdict: str, lines=(), **result) -> None:
        """判定を先頭に、主な数字と注意だけを画面に出す。詳しい内容はファイルに残す。"""
        print("判定:", verdict)
        for text in lines:
            print(" ", text)
        for text in self.notes:
            print("注意:", text)
        self.report.meta["summary"] = self.size
        shown = {k: v for k, v in vars(self.args).items() if v is not None and k not in ("out", "data")}
        self.report.write(verdict, self.notes, {**shown, **self.settings})
        clean = lambda v: v.item() if hasattr(v, "item") else str(v)  # noqa: E731
        (self.out / "result.json").write_text(json.dumps({"verdict": verdict, **result, "notes": self.notes}, ensure_ascii=False,
                                                         indent=1, default=clean), encoding="utf-8")


# ---------- 時系列 ----------

def acf(x: np.ndarray, lags: int) -> np.ndarray:
    """0〜lags時点前との自己相関。"""
    z = x - x.mean()
    return np.array([z[k:] @ z[:len(z) - k] for k in range(lags + 1)]) / (z @ z)


def find_period(x: np.ndarray) -> int | None:
    """周期を探す。傾向に引きずられないよう、差を取った系列の自己相関の山を見る。"""
    n = len(x)
    lags = min(n // 3, 400)
    r = acf(np.diff(x), lags)
    edge = 3 / np.sqrt(n)
    tops = [k for k in range(2, lags) if r[k] > edge and r[k] >= r[k - 1] and r[k] >= r[k + 1]]
    if not tops:
        return None
    high = max(r[k] for k in tops)
    # 7、14、21…のように倍数にも山が出るので、十分に高い山のうち最も短いものを選ぶ
    for k in tops:
        if r[k] >= .7 * high and r[k] > .2 and (2 * k > lags or r[2 * k - 1:2 * k + 2].max() > edge):
            return k
    return None


def comparing(p) -> None:
    """2つのデータを比べる手法の引数。"""
    p.add_argument("--compare", help="比べる相手のファイル（data が基準になる）")
    p.add_argument("--by", help="1つの表の中で比べるとき、2つを区別する列")
    p.add_argument("--base", help="--by の列で、基準にする値")
    p.add_argument("--target", help="--by の列で、比べる相手の値")


s = ds.short


def chance(p: float) -> str:
    """p値の表示。0に見えないようにする。"""
    return "0.001未満" if p < .001 else f"{p:.3f}"
