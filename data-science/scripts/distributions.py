"""分布を当てはめる手法（確率密度推定、最尤法、カーネル密度推定、尤度）で共有する部品。"""
from __future__ import annotations

from dataclasses import dataclass

import ds_common as ds  # noqa: F401  不足ライブラリの案内を先に出す

import numpy as np
from scipy import special, stats


@dataclass
class Family:
    name: str       # 表示名
    dist: object    # scipy.stats の分布
    values: str     # any / positive / count / binary
    params: tuple   # 推定する値の名前
    use: str        # 当てはまりやすいデータ

    def fits(self, x) -> bool:
        whole = (x == np.round(x)).all() and (x >= 0).all()
        return {"any": True, "positive": (x > 0).all(), "count": whole, "binary": np.isin(x, [0, 1]).all()}[self.values]

    def estimate(self, x) -> tuple:
        """最尤推定。計算式があるものは式で、ないものは数値計算で求める。"""
        m = float(x.mean())
        if self.dist is stats.norm:
            return m, float(x.std())
        if self.dist is stats.lognorm:
            return float(np.log(x).mean()), float(np.log(x).std())
        if self.dist in (stats.expon, stats.poisson, stats.bernoulli):
            return (m,)
        if self.dist is stats.t:
            return tuple(map(float, stats.t.fit(x)))
        a, _, scale = self.dist.fit(x, floc=0)
        return float(a), float(scale)

    def freeze(self, theta):
        """推定した値から、scipy の分布を作る。"""
        d = self.dist
        if d is stats.lognorm:
            return d(theta[1], scale=np.exp(theta[0]))
        if d is stats.expon:
            return d(scale=theta[0])
        if d in (stats.gamma, stats.weibull_min):
            return d(theta[0], scale=theta[1])
        return d(*theta)

    def log(self, x, theta):
        """1件ごとの対数尤度。"""
        frozen = self.freeze(theta)
        return frozen.logpmf(x) if self.values in ("count", "binary") else frozen.logpdf(x)


FAMILIES = {
    "normal": Family("正規分布", stats.norm, "any", ("平均", "標準偏差"), "身長、測定誤差など、左右対称の値"),
    "t": Family("t分布", stats.t, "any", ("自由度", "中心", "広がり"), "左右対称で、極端な値がときどき出る値"),
    "lognormal": Family("対数正規分布", stats.lognorm, "positive", ("対数の平均", "対数の標準偏差"), "所得、価格など、右に長く伸びる正の値"),
    "gamma": Family("ガンマ分布", stats.gamma, "positive", ("形", "広がり"), "金額や所要時間など、右に伸びる正の値"),
    "weibull": Family("ワイブル分布", stats.weibull_min, "positive", ("形", "広がり"), "故障や寿命までの時間"),
    "exponential": Family("指数分布", stats.expon, "positive", ("平均",), "次の出来事が起きるまでの間隔"),
    "poisson": Family("ポアソン分布", stats.poisson, "count", ("平均",), "一定期間の件数（0、1、2…）"),
    "bernoulli": Family("ベルヌーイ分布", stats.bernoulli, "binary", ("割合",), "起きた・起きないの2通り（1と0）"),
}


def usable(x) -> list[str]:
    """データに当てはめられる分布。0と1だけ、または少ない種類の件数なら、その専用の分布だけにする。"""
    if FAMILIES["bernoulli"].fits(x):
        return ["bernoulli"]
    if FAMILIES["poisson"].fits(x) and len(np.unique(x)) <= 30:
        return ["poisson"]
    return [k for k, f in FAMILIES.items() if f.values in ("any", "positive") and f.fits(x)]


# ---------- カーネル密度推定 ----------

def silverman(x) -> float:
    """よく使われる目安の帯域幅。"""
    spread = min(x.std(ddof=1), np.subtract(*np.percentile(x, [75, 25])) / 1.349) or x.std(ddof=1)
    return float(.9 * spread * len(x) ** -.2)


def kernel_log(at, x, h, lower=None, leave=False):
    """x に置いた正規分布の山を足した、at での対数密度。lower を渡すと、その値より下にはみ出した分を折り返す。

    leave=True なら、at と x は同じ点とみなし、自分自身の山を除く（1件抜き）。
    """
    out = np.empty(len(at))
    for k in range(0, len(at), 1000):
        part = -.5 * ((at[k:k + 1000, None] - x) / h) ** 2
        if leave:
            part[np.arange(len(part)), np.arange(k, k + len(part))] = -np.inf
        total = special.logsumexp(part, axis=1)
        if lower is not None:
            total = np.logaddexp(total, special.logsumexp(-.5 * ((at[k:k + 1000, None] + x - 2 * lower) / h) ** 2, axis=1))
        out[k:k + 1000] = total
    count = len(x) - leave
    return out - np.log(count * h * np.sqrt(2 * np.pi))


def choose_width(x, rng, lower=None) -> tuple[float, np.ndarray, np.ndarray]:
    """1件抜きの当てはまりが最もよい帯域幅。(幅, 試した幅, 1件あたりの対数尤度) を返す。"""
    if len(x) > 2000:
        x = rng.choice(x, 2000, replace=False)
    base = silverman(x)
    widths = base * np.geomspace(.15, 3, 25)
    # 同じ値が何度も現れると、幅が0に近いほど良く見えるため、値の刻みより細かくはしない
    step = np.diff(np.unique(x))
    if len(np.unique(x)) < .9 * len(x):
        widths = widths[widths >= np.median(step)] if (widths >= np.median(step)).any() else widths[-1:]
    score = np.array([kernel_log(x, x, h, lower, leave=True).clip(-700).mean() for h in widths])
    return float(widths[score.argmax()]), widths, score
