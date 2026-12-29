"""時系列の水準・傾向・周期を追いかけ、この先の値を幅つきで予測する。

過去の時点に立って先を予測し、実際と比べることを繰り返して（バックテスト）、精度を確かめる。

例: python train.py --data prepared --out results
    python train.py --data prepared --out results --steps 30 --season 7
"""
from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import forecasting as fc  # noqa: E402

import numpy as np  # noqa: E402

ALPHA = [0.01, 0.03, 0.08, 0.15, 0.3, 0.5, 0.8, 0.95]  # 水準をどれだけ新しい値に寄せるか
BETA = [0.02, 0.1, 0.3]    # 傾向（alphaに対する比）
PHI = [0.9, 0.98]          # 傾向を1時点ごとにどれだけ弱めるか
GAMMA = [0.0, 0.05, 0.15, 0.4]  # 周期の形


def smooth(y, m, trend, origins) -> dict:
    """多くの重みの組を同時に計算し、各時点に立ったときに、それまでの誤差が最小だった組の状態を返す。

    重みは、その時点までのデータだけで選ぶ。m は1周期の時点数（1なら周期なし）。
    """
    grid = np.array(list(product(ALPHA, BETA if trend else [0.0], PHI if trend else [1.0], GAMMA if m > 1 else [0.0]))).T
    alpha, beta, phi, gamma = grid
    head = min(2 * m, len(y)) if m > 1 else min(10, len(y))
    t = np.arange(head)
    ok = np.isfinite(y[:head])
    slope, start = np.polyfit(t[ok], y[:head][ok], 1) if ok.sum() > 2 else (0.0, np.nanmean(y[:head]))
    if not trend:
        slope, start = 0.0, np.nanmean(y[:head])
    season = np.zeros((m, grid.shape[1]))
    if m > 1:
        rest = np.where(ok, y[:head] - start - slope * t, np.nan)
        shape = np.array([np.nanmean(rest[i::m]) if np.isfinite(rest[i::m]).any() else 0.0 for i in range(m)])
        season += (shape - shape.mean())[:, None]
    level = np.full(grid.shape[1], start - slope)
    drift = np.full(grid.shape[1], slope)
    errors, loss, found = np.zeros((len(y), grid.shape[1])), np.zeros(grid.shape[1]), {}
    for i in range(len(y) + 1):
        if i in origins:
            best = int(loss.argmin())
            found[i] = {"level": level[best], "drift": drift[best], "season": np.roll(season[:, best], -(i % m)),
                        "weights": grid[:, best], "errors": errors[head:i, best][np.isfinite(y[head:i])]}
        if i == len(y):
            break
        base = level + phi * drift
        error = y[i] - base - season[i % m] if np.isfinite(y[i]) else np.zeros_like(level)  # 抜けた時点は飛ばす
        level, drift = base + alpha * error, phi * drift + alpha * beta * error
        season[i % m] += gamma * (1 - alpha) * error
        errors[i] = error
        if i >= head:  # 出発点を決めるのに使った区間は、重み選びに数えない
            loss = loss + error ** 2
    return found


def project(state, steps, rng=None, paths=500):
    """この先の値を計算する。rngを渡すと、過去の誤差を混ぜた多数の道筋を返す。"""
    alpha, beta, phi, gamma = state["weights"]
    size = paths if rng is not None else 1
    level, drift = np.full(size, state["level"]), np.full(size, state["drift"])
    season, m = np.tile(state["season"][:, None], (1, size)), len(state["season"])
    pool, out = state["errors"], []
    for h in range(steps):
        base = level + phi * drift
        error = rng.choice(pool, size) if rng is not None and len(pool) else np.zeros(size)
        out.append(base + season[h % m] + error)
        level, drift = base + alpha * error, phi * drift + alpha * beta * error
        season[h % m] += gamma * (1 - alpha) * error
    return np.array(out) if rng is not None else np.array(out)[:, 0]


def analyze(y, m, steps, seed) -> dict | None:
    """1系列について、型を選び、バックテストし、この先を予測する。"""
    n, rng = len(y), np.random.default_rng(seed)
    origins = fc.split_origins(n, m, steps)
    if origins is None:
        return None
    choose, test = origins
    logs = [False, True] if np.nanmin(y) > 0 else [False]

    best = None
    for season, trend, log in product([False, True] if m > 1 else [False], [False, True], logs):
        states = smooth(np.log(y) if log else y, m if season else 1, trend, {*choose, *test, n})
        back = np.exp if log else lambda v: v
        loss = np.nanmean([fc.mae(y[o:o + steps], back(project(states[o], steps))) for o in choose])
        if best is None or loss < best["loss"] * 0.99:  # 差が1%未満なら、単純な型を残す
            best = {"loss": loss, "states": states, "back": back, "season": season, "trend": trend, "log": log}
    states, back = best.pop("states"), best.pop("back")
    rows = []
    for o in test:
        actual, guess = y[o:o + steps], back(project(states[o], steps))
        low, high = np.quantile(back(project(states[o], steps, rng)), [0.1, 0.9], axis=1)
        rows.append({"origin": o, "actual": actual, "guess": guess, "low": low, "high": high,
                     "mae": fc.mae(actual, guess), "simple": {k: fc.mae(actual, v) for k, v in fc.simple(y, o, steps, m).items()}})
    low, high = np.quantile(back(project(states[n], steps, rng, 2000)), [0.1, 0.9], axis=1)
    shape = states[n]["season"] if best["season"] else None
    if shape is not None and best["log"]:
        shape = (np.exp(shape) - 1) * 100
    kind = "水準" + "＋傾向" * best["trend"] + "＋周期" * best["season"] + "（比率で変動）" * best["log"]
    return {"kind": kind, "shape": shape, "percent": best["log"], "tests": rows, "forecast": back(project(states[n], steps)), "low": low, "high": high}


if __name__ == "__main__":
    fc.run("holt-winters", "Holt-Winters法", __doc__, analyze)
