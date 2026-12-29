"""表の列を調べる: 連続値とカテゴリの内訳、種類の多い列、数値か区分か疑わしい列。"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent / "references" / "data-conversion" / "scripts"))
from convert import infer_kind, to_number  # noqa: E402  判定を実際の変換とそろえる

MANY_LEVELS = 50  # convert.py が 0/1 の列に展開する種類数の上限と同じ

# 量を表す名前（「店舗数」など）は、区分を表す語を含んでいても疑わない
AMOUNT = re.compile(r"(数|率|額|量|価格|単価|金|円|回|件|比|歳|年齢|点|点数|時間|日数|割合|平均|合計|順位|売上|費|高|人口|面積|距離)([（(].*)?$"
                    r"|(^|[_\s])(count|num|amount|price|rate|ratio|total|sum|avg|mean|size|age|sales|cnt|qty)$", re.I)
CODE = re.compile(r"コード|番号|区分|種別|種類|分類|カテゴリ|地域|地区|都道府県|職業|業種|部門|部署|店舗|支店|商品|曜日|クラスタ|郵便"
                  r"|(^|[_\s])(id|code|type|category|class|zip|region|area|store|shop|dept|no)$", re.I)
IDENTIFIER = re.compile(r"番号|コード|(^|[_\s])(id|no|code)$|ID$", re.I)


def suspicion(name, col, kind: str) -> str:
    """数値か区分か、人に確かめたい列なら code（区分の疑い）/ id（識別番号の疑い）/ dirty（数値に文字が混在）を返す。"""
    values = col.dropna()
    if kind in ("category", "id_or_text"):
        text = values.astype(str).str.strip()
        share = to_number(values).notna().mean()
        return "dirty" if .8 <= share < 1 and not text.str.match(r"^0\d+$").any() else ""
    if kind != "numeric" or pd.api.types.is_bool_dtype(col):
        return ""
    number = to_number(values)
    count = number.nunique()
    # 2種類だけなら、数値のままでも区分として扱っても結果は変わらない
    if count <= 2 or (number != number.round()).any() or (number < 0).any():
        return ""
    words = re.sub(r"([a-z])([A-Z])", r"\1_\2", str(name)).strip()
    if AMOUNT.search(words):
        return ""
    if CODE.search(words):
        if count > max(MANY_LEVELS, len(number) * .5) or count == len(number) > 20:
            return "id" if IDENTIFIER.search(words) else ""
        return "code"
    # 名前で分からなくても、101, 205 のような同じ桁の番号が何度も現れるなら確かめる（西暦と、きりのよい数は除く）
    low, high = number.min(), number.max()
    same_digits = low >= 100 and len(str(int(low))) == len(str(int(high)))
    if same_digits and count <= 30 and count <= len(number) / 10 and not (1900 <= low and high <= 2100) and (number % 10 != 0).any():
        return "code"
    return ""


def survey(df: pd.DataFrame, categorical=(), numeric=()) -> dict:
    """列の内訳を返す。categorical / numeric は、ユーザーに確かめ済みの列。"""
    amounts, categories, flags, many, doubts = [], [], [], [], {"code": [], "id": [], "dirty": []}
    for name in df.columns:
        col = df[name]
        kind = "category" if name in categorical else infer_kind(col)
        if name not in categorical and name not in numeric:
            doubt = suspicion(name, col, kind)
            if doubt:
                doubts[doubt].append(name)
            if doubt == "id":
                continue
        if kind == "vector":
            amounts.append(name)
        elif kind in ("numeric", "category"):
            count = col.dropna().astype(str).nunique()
            if count < 2:
                continue
            if kind == "numeric":
                (flags if count == 2 else amounts).append(name)
            else:
                categories.append(name)
                if count > MANY_LEVELS:
                    many.append((name, count))
    return {"amounts": amounts, "categories": categories, "flags": flags, "many": many, "doubts": doubts}


def balance(found: dict) -> str | None:
    """number（連続値が中心）/ mixed（混在）/ category（カテゴリが中心）。0と1だけの列はカテゴリに数える。"""
    amounts, groups = len(found["amounts"]), len(found["categories"]) + len(found["flags"])
    if amounts + groups == 0:
        return None
    share = groups / (amounts + groups)
    return "category" if share > .5 else "mixed" if share >= .1 else "number"
