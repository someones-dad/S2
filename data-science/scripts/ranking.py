"""分類の予測（確率や点数）の良し悪しを調べる手法（roc-curve、auc）で共有する部品。"""
from __future__ import annotations

import ds_common as ds
from stats_tools import Study, names

import numpy as np
from scipy import stats

ROW = "元データの行番号（0始まり）"
YES = ("1", "1.0", "True", "true", "はい", "有", "あり", "yes", "Yes")


def options(p) -> None:
    p.add_argument("--actual", help="実際の結果の列（省略すると「実際」）")
    p.add_argument("--positive", help="見つけたい側の値（例: はい）")
    p.add_argument("--low", action="store_true", help="値が小さいほど、見つけたい側らしいとき")


class Scores:
    """正解と、比べる予測の列。test_predictions.csv（各手法の train.py の出力）なら、列は自動で見つける。"""

    def __init__(self, study: Study):
        self.study, a = study, study.args
        self.frame = study.df
        self.actual = study.need(a.actual or "実際")
        known = self.frame[self.actual].notna()
        if not known.all():
            study.notes.append(f"実際の結果が空の{int((~known).sum())}件を除きました。")
        self.frame = study.df = self.frame[known].reset_index(drop=True)
        self.label = self.frame[self.actual].astype(str)
        self.kinds = list(self.label.value_counts().index)
        if len(self.kinds) < 2:
            ds.fail(f"「{self.actual}」が1種類しかなく、見分けられるかを調べられません。")
        if len(self.kinds) > 20:
            ds.fail(f"「{self.actual}」が{len(self.kinds)}種類あります。分類の結果（はい・いいえなど）の列を --actual で指定してください。")
        self.probability = {c[3:]: c for c in self.frame if c.startswith("確率_") and c[3:] in self.kinds}

    def positive(self) -> str:
        """見つけたい側の値を決める。"""
        given, column = self.study.args.positive, names(self.study.args.column or "")
        if given is None and len(column) == 1 and column[0][3:] in self.probability:
            given = column[0][3:]
        if given is None and len(self.kinds) == 2:
            given = next((k for k in self.kinds if k in YES), None)
            if given is None and len(self.probability) == 2:  # 変換時の2つ目のクラス
                given = list(self.probability)[-1]
                self.study.notes.append(f"「{given}」を見つけたい側とみなしました。違う場合は --positive で指定してください。")
        if given is None or given not in self.kinds:
            ds.fail(f"--positive で、見つけたい側の値を指定してください。「{self.actual}」の値: {', '.join(self.kinds)}")
        return given

    def columns(self, positive: str) -> list[str]:
        chosen = names(self.study.args.column or "") or ([self.probability[positive]] if positive in self.probability else [])
        if not chosen:
            ds.fail(f"--column で、予測した確率か点数の列を指定してください。列: {', '.join(self.frame.columns[:30])}")
        return [self.study.need(c) for c in chosen]

    def take(self, columns: list[str], positive: str) -> tuple[np.ndarray, np.ndarray]:
        """(正解の0/1, 点数 (件数, 列数))。点数は、大きいほど見つけたい側らしい向きにそろえる。"""
        score = np.column_stack([self.study.number(c).to_numpy() for c in columns])
        keep = ~np.isnan(score).any(axis=1)
        if not keep.all():
            self.study.notes.append(f"予測が欠けた{int((~keep).sum())}件を除きました。")
        y = (self.label == positive).to_numpy()[keep].astype(int)
        self.keep = keep
        count = int(y.sum()), int((1 - y).sum())
        if min(count) < 5:
            ds.fail(f"「{positive}」が{count[0]}件、それ以外が{count[1]}件です。どちらも5件以上必要です。")
        if min(count) < 30:
            self.study.notes.append(f"少ない側が{min(count)}件しかなく、結果のぶれが大きい状態です。")
        self.study.size = f"{positive} {count[0]:,}件 / それ以外 {count[1]:,}件"
        return y, -score[keep] if self.study.args.low else score[keep]


def delong(y: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """各列のAUCと、その共分散（DeLongの方法）。同じ点数は0.5勝と数える。"""
    a, b = score[y == 1], score[y == 0]
    m, n = len(a), len(b)
    whole = stats.rankdata(np.vstack([a, b]), axis=0)
    win_a = (whole[:m] - stats.rankdata(a, axis=0)) / n          # 見つけたい側の1件が、相手の何割に勝つか
    win_b = 1 - (whole[m:] - stats.rankdata(b, axis=0)) / m      # 相手の1件が、見つけたい側の何割に負けるか
    cov = np.atleast_2d(np.cov(win_a.T)) / m + np.atleast_2d(np.cov(win_b.T)) / n
    return win_a.mean(axis=0), cov


def interval(auc: float, se: float) -> tuple[float, float]:
    """95%区間。0〜1からはみ出さないよう、対数オッズの目盛りで求める。"""
    if se == 0 or not 0 < auc < 1:
        return auc, auc
    center, half = np.log(auc / (1 - auc)), 1.96 * se / (auc * (1 - auc))
    return tuple(float(1 / (1 + np.exp(-v))) for v in (center - half, center + half))


def curve(y: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(しきい値, 空振りの割合, 見つけた割合)。しきい値以上を「該当」とする。先頭は、だれも選ばない場合。"""
    order = np.argsort(-score, kind="stable")
    s, hit = score[order], y[order]
    last = np.r_[s[1:] != s[:-1], True]
    found, wrong = np.cumsum(hit)[last], np.cumsum(1 - hit)[last]
    return np.r_[np.inf, s[last]], np.r_[0, wrong / (len(y) - y.sum())], np.r_[0, found / y.sum()]


def grade(auc: float) -> str:
    return "ほぼ完全に" if auc >= .97 else "よく" if auc >= .85 else "ある程度" if auc >= .7 else "少しだけ"


def warn_auc(study: Study, auc: float, low: float) -> None:
    if auc > .99:
        study.notes.append("見分けが良すぎます。予測時点で手に入らない情報や、学習に使ったデータが混ざっていないか確認してください。")
    if auc < .5 and low < .5:
        study.notes.append("0.5を下回っています。値が小さいほど見つけたい側らしいなら --low を、見つけたい側が逆なら --positive を指定してください。")


def pct(share: float) -> str:
    """割合の表示。1件でも漏れがあれば100%と、1件でもあれば0%と書かない。"""
    text = f"{share:.0%}"
    return f"{share:.1%}" if (text == "100%" and share < 1) or (text == "0%" and share > 0) else text
