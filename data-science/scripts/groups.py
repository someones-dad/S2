"""グループ分けの手法で共有する部品（各グループの特徴、位置の図）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import ds_common as ds


class Profile:
    """各グループの特徴を、元の単位の平均（0/1の列は割合）でまとめる。labelsが負の行は、どのグループにも入れない。"""

    def __init__(self, X, labels, names, data: Path):
        self.X, self.labels, self.names, self.k = X, labels, names, int(labels.max()) + 1
        self.sizes = np.bincount(labels[labels >= 0], minlength=self.k)
        stats = json.loads((data / "transform.json").read_text(encoding="utf-8"))["stats"]
        flag = [bool(np.isin(X[:, j], (0, 1)).all()) for j in range(len(names))]
        original = np.column_stack([X[:, j] if flag[j] else X[:, j] * stats[n]["std"] + stats[n]["mean"]
                                    for j, n in enumerate(names)])
        self.table = pd.DataFrame({"変数": names, "全体": original.mean(axis=0),
                                   **{f"グループ{c + 1}": original[labels == c].mean(axis=0) for c in range(self.k)}})
        spread = np.where(X.std(axis=0) > 1e-9, X.std(axis=0), 1)
        self.gap = np.array([(X[labels == c].mean(axis=0) - X.mean(axis=0)) / spread for c in range(self.k)])

    def show(self) -> None:
        for c in range(min(self.k, 12)):
            top = np.argsort(-np.abs(self.gap[c]))[:4]
            features = "、".join(f"{self.names[j]} {ds.short(self.table.iloc[j, c + 2])}（全体{ds.short(self.table['全体'][j])}）"
                                for j in top)
            print(f"  グループ{c + 1}: {self.sizes[c]}件（{self.sizes[c] / len(self.X):.0%}） {features}")
        if self.k > 12:
            print(f"  ほか{self.k - 12}グループは profile.csv を参照")

    def figures(self, report, seed: int) -> None:
        from matplotlib.colors import LinearSegmentedColormap
        from sklearn.decomposition import PCA

        X, labels, gap, sizes = self.X, self.labels, self.gap, self.sizes
        k = min(self.k, 12)
        show = np.argsort(-np.abs(gap).max(axis=0))[:20]
        fig, ax = report.plt.subplots(figsize=(min(12, 3.5 + 1.1 * k), 0.42 * len(show) + 1.4))
        ax.imshow(gap[:k, show].T, cmap=LinearSegmentedColormap.from_list("d", [ds.BLUE, "#efefef", ds.ORANGE]),
                  vmin=-2, vmax=2, aspect="auto")
        for i, j in enumerate(show):
            for c in range(k):
                ax.text(c, i, ds.short(self.table.iloc[j, c + 2]), ha="center", va="center", fontsize=9)
        ax.set_xticks(range(k), [f"グループ{c + 1}\n{sizes[c]}件" for c in range(k)], fontsize=10 if k <= 8 else 8)
        ax.set_yticks(range(len(show)), [self.names[j] for j in show])
        ax.grid(False)
        report.figure(fig, "profile.png", "各グループの特徴",
                      "数字は平均（0/1の列は割合）です。オレンジは全体より高く、青は低いことを表します。色の濃い変数が、そのグループの特徴です。")
        if X.shape[1] < 2:
            return
        flat = PCA(2, random_state=seed).fit(X)
        xy, panels = flat.transform(X), [(f"グループ{c + 1}", labels == c) for c in range(k)]
        if (labels < 0).any():
            panels.append(("外れ値", labels < 0))
        columns = min(len(panels), 3)
        rows = -(-len(panels) // columns)
        fig, axes = report.plt.subplots(rows, columns, figsize=(8, 8 / columns * rows), squeeze=False, sharex=True, sharey=True)
        for ax in axes.flat:
            ax.set(xticks=[], yticks=[])
        for ax in axes.flat[len(panels):]:
            ax.axis("off")
        for ax, (title, member) in zip(axes.flat, panels):
            ax.scatter(*xy.T, s=5, color="#d9d9d9", lw=0)
            ax.scatter(*xy[member].T, s=7, color=ds.INK if title == "外れ値" else ds.BLUE, lw=0)
            ax.set_title(title, fontsize=11)
        report.figure(fig, "map.png", "グループの位置",
                      f"全変数を2つの軸に縮めた図です（元の情報の{flat.explained_variance_ratio_.sum():.0%}）。"
                      "縮める際に失われた情報があるため、図の上で重なっていても、実際には離れていることがあります。")
