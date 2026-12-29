"""決定木とランダムフォレストで共有する部品（木の保存・予測、変数のまとめ方）。"""
from __future__ import annotations

import numpy as np


def pack(models, classification: bool) -> dict:
    """scikit-learnの木を、安全に保存できる数値の配列に直す（値は、クラスの割合か平均）。"""
    trees = [m.tree_ for m in models]
    offset = np.cumsum([0] + [t.node_count for t in trees])
    value = np.concatenate([t.value[:, 0, :] for t in trees])
    if classification:
        value = value / value.sum(axis=1, keepdims=True)
    child = lambda side: np.concatenate([np.where(getattr(t, side) < 0, -1, getattr(t, side) + o)  # noqa: E731
                                         for t, o in zip(trees, offset)])
    return {"root": offset[:-1], "left": child("children_left"), "right": child("children_right"),
            "feature": np.concatenate([t.feature for t in trees]), "threshold": np.concatenate([t.threshold for t in trees]),
            "value": value}


def leaves(model: dict, X) -> np.ndarray:
    """各データが行き着く葉の番号 (件数, 木の本数)。"""
    X = np.asarray(X, dtype=np.float32)  # scikit-learnは32ビットで比べるため、合わせる
    node = np.tile(model["root"], (len(X), 1))
    row = np.arange(len(X))[:, None]
    while (inside := model["left"][node] >= 0).any():
        go_left = X[row, np.maximum(model["feature"][node], 0)] <= model["threshold"][node]
        node = np.where(inside, np.where(go_left, model["left"][node], model["right"][node]), node)
    return node


def predict(model: dict, X, task: str) -> np.ndarray:
    out = np.concatenate([model["value"][leaves(model, X[i:i + 2000])].mean(axis=1) for i in range(0, len(X), 2000)])
    return {"regression": out[:, 0], "binary": out[:, -1]}.get(task, out)


def group_columns(names: list[str], transform: dict) -> dict[str, list[int]]:
    """0/1に展開した列を、元の列ごとにまとめる（{元の列名: 列番号の一覧}）。"""
    flags = {f"{c['name']}={v}": c["name"] for c in transform["columns"] if c["kind"] == "category" for v in c["categories"]}
    groups: dict[str, list[int]] = {}
    for j, name in enumerate(names):
        base, bracket, lag = name.rpartition("（")
        label = flags.get(name) or (flags[base] + bracket + lag if base in flags else name)
        groups.setdefault(label, []).append(j)
    return groups


def range_note(y_train, y_test) -> list[str]:
    """木は学習データの範囲を超えて予測できない。テストに範囲外の値が多ければ知らせる。"""
    outside = np.mean((y_test < y_train.min()) | (y_test > y_train.max()))
    return [f"テストの{outside:.0%}は、学習データの範囲を超える値です。木の手法は範囲外を予測できません。"
            "増減が続くデータでは linear と比べてください。"] if outside > 0.05 else []
