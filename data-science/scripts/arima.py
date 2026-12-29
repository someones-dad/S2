"""ARIMA・SARIMAの計算（次数の選択、係数の推定、予測）。arima と sarima の train.py から使う。

型は (p,d,q)(P,D,Q)[m]。
  d, D  何回、直前や1周期前との差を取るか
  p, P  過去の値を何個使うか（Pは1周期おき）
  q, Q  過去の予測の外れを何個使うか（Qは1周期おき）
係数は、1時点先の予測誤差の2乗の合計が最小になるように決める（条件つき最小二乗法）。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter
from scipy.stats import chi2

import forecasting as fc


def fill(y, m):
    """抜けた時点を、前後（周期があれば、同じ位置の平均からの差）で補う。"""
    y, ok = np.array(y, float), np.isfinite(y)
    if ok.all():
        return y
    base = np.zeros(len(y))
    if m > 1:
        for i in range(m):
            here = y[i::m][ok[i::m]]
            base[i::m] = here.mean() if len(here) else y[ok].mean()
    at = np.arange(len(y))
    y[~ok] = np.interp(at[~ok], at[ok], (y - base)[ok]) + base[~ok]
    return y


def difference(y, d, D, m):
    for _ in range(D):
        y = y[m:] - y[:-m]
    return np.diff(y, d)


def steady(raw):
    """自由な数の組を、発散しない係数の組に移す（偏自己相関を経由する変換）。"""
    out = np.zeros(0)
    for r in np.tanh(raw):
        out = np.append(out - r * out[::-1], r)
    return out


def spread(coef, gap):
    poly = np.zeros(len(coef) * gap + 1)
    poly[0], poly[gap::gap] = 1.0, coef
    return poly


def polynomials(raw, order, m):
    """過去の値の係数と、過去の外れの係数を、1本ずつの式にまとめる。"""
    p, _, q, P, _, Q = order
    a, b, c, e = np.split(np.asarray(raw[:p + q + P + Q], float), np.cumsum([p, q, P]))
    parts = steady(a), steady(b), steady(c), steady(e)
    return (np.convolve(spread(-parts[0], 1), spread(-parts[2], m)),
            np.convolve(spread(-parts[1], 1), spread(-parts[3], m)), parts)


def fit(y, order, m, mean, start=None) -> dict | None:
    """係数を推定する。mean は、差を取った後の平均（元の値では増え方）を含めるか。"""
    w = difference(y, order[1], order[4], m)
    size = order[0] + order[2] + order[3] + order[5]
    if len(w) < max(10, 2 * (size + 2)):
        return None
    scale = w.std()
    center = w.mean() if mean else 0.0
    if scale < 1e-9 * max(1.0, np.abs(y).max()):
        return {"order": order, "m": m, "raw": np.zeros(size), "mean": center, "errors": w - center, "aicc": -np.inf, "size": size}
    z = (w - center) / scale

    def errors(x):
        ar, ma, _ = polynomials(x, order, m)
        return lfilter(ar, ma, z - (x[size] if mean else 0.0))
    x = np.zeros(size + mean) if start is None else start
    if size:
        x = least_squares(errors, np.clip(x, -2.9, 2.9), bounds=(-3, 3), max_nfev=60).x
    e = errors(x) * scale
    n, k = len(w), size + mean + 1
    aicc = n * np.log(np.mean(e ** 2)) + 2 * k + 2 * k * (k + 1) / max(n - k - 1, 1)
    return {"order": order, "m": m, "raw": x, "mean": center + (x[size] * scale if mean else 0.0), "errors": e, "aicc": aicc, "size": size}


def forecast(y, model, steps, rng=None, paths=500):
    """この先の値。rngを渡すと、過去の外れを引き直した多数の道筋を返す。"""
    order, m = model["order"], model["m"]
    ar, ma, _ = polynomials(model["raw"], order, m)
    full = ar
    for _ in range(order[1]):
        full = np.convolve(full, [1, -1])
    for _ in range(order[4]):
        full = np.convolve(full, spread(np.array([-1.0]), m))
    lag, constant = len(full) - 1, model["mean"] * ar.sum()
    past, errors = list(y[-lag:]) if lag else [], np.r_[np.zeros(len(ma)), model["errors"]]
    out = []
    for h in range(steps):
        value = constant - (np.dot(full[1:], past[::-1][:lag]) if lag else 0.0)
        if h + 1 < len(ma):  # まだ分かっている外れの影響
            known = errors[::-1][:len(ma) - 1 - h]
            value += np.dot(ma[h + 1:], known)
        out.append(value)
        past.append(value)
    out = np.array(out)
    if rng is None:
        return out
    echo = lfilter(ma, full, np.r_[1.0, np.zeros(steps - 1)])  # 1回の外れが、その後にどれだけ残るか
    pool = model["errors"] - model["errors"].mean()
    draws = rng.choice(pool, (steps, paths))
    return out[:, None] + np.array([echo[:h + 1][::-1] @ draws[:h + 1] for h in range(steps)])


def level_test(w) -> float:
    """KPSS検定の統計量。0.463を超えると、水準が動いている（差を取る必要がある）とみなす。"""
    n, e = len(w), w - w.mean()
    lags = int(4 * (n / 100) ** 0.25)
    power = (e ** 2).sum() + 2 * sum((1 - i / (lags + 1)) * (e[i:] * e[:-i]).sum() for i in range(1, lags + 1))
    return float((np.cumsum(e) ** 2).sum() / n / power) if power > 1e-12 else 0.0


def cycle_strength(y, m) -> float:
    """周期の強さ（0〜1）。ゆるやかな動きを除いた後、同じ位置の平均でどれだけ説明できるか。"""
    if m < 2 or len(y) < 3 * m:
        return 0.0
    window = np.ones(m) if m % 2 else np.r_[0.5, np.ones(m - 1), 0.5]
    rest = y[len(window) // 2:len(y) - (len(window) - 1) // 2 or None]
    rest = rest[:len(y) - len(window) + 1] - np.convolve(y, window / m, "valid")
    cycle = np.array([rest[i::m].mean() for i in range(m)])[np.arange(len(rest)) % m]
    return float(max(0.0, 1 - (rest - cycle).var() / rest.var())) if rest.var() > 1e-12 else 0.0


def choose_order(y, m, seasonal, fixed=None, shortest=None):
    """差を取る回数は検定で、残りの次数は、当てはまりと単純さの釣り合い（AICc）で決める。

    shortest は、この型を使う最も短い履歴の長さ。それより長くさかのぼる型は選ばない。
    """
    def fits(order):
        size, used = order[0] + order[2] + order[3] + order[5], order[1] + order[4] * m
        room = shortest or len(y)
        return room - used >= max(10, 2 * (size + 2)) and room > used + order[0] + order[3] * m
    if fixed and not fits(fixed):
        return None
    if fixed:
        found = [fit(y, fixed, m, mean) for mean in ((False, True) if fixed[1] + fixed[4] < 2 else (False,))]
        return min((f for f in found if f), key=lambda f: f["aicc"], default=None)
    D = int(seasonal and cycle_strength(y, m) > 0.64 and fits((0, 0, 0, 0, 1, 0)))
    d = 0
    while d < 2 and len(y) - d - D * m > 12 and level_test(difference(y, d, D, m)) > 0.463:
        d += 1
    tried = {}

    def look(p, q, P, Q, mean):
        key = (p, q, P, Q, mean)
        if (key not in tried and 0 <= min(key) and max(p, q) <= 4 and max(P, Q) <= (2 if seasonal else 0)
                and p + q + P + Q <= 6 and not (mean and d + D > 1) and fits((p, d, q, P, D, Q))):
            tried[key] = fit(y, (p, d, q, P, D, Q), m, mean)
        return tried.get(key)
    s, c = int(seasonal), d + D < 2
    for p, q, P, Q in ((2, 2, s, s), (0, 0, 0, 0), (1, 0, s, 0), (0, 1, 0, s)):
        look(p, q, P, Q, c)
    look(0, 0, 0, 0, False)
    while True:  # 良い型の近くを試し、改善しなくなるまで続ける
        ready = {k: v for k, v in tried.items() if v}
        if not ready:
            return None
        best = min(ready, key=lambda k: ready[k]["aicc"])
        p, q, P, Q, mean = best
        for dp, dq, dP, dQ in ((1, 0, 0, 0), (-1, 0, 0, 0), (0, 1, 0, 0), (0, -1, 0, 0), (1, 1, 0, 0), (-1, -1, 0, 0),
                               (0, 0, 1, 0), (0, 0, -1, 0), (0, 0, 0, 1), (0, 0, 0, -1), (0, 0, 1, 1), (0, 0, -1, -1)):
            look(p + dp, q + dq, P + dP, Q + dQ, mean)
        look(p, q, P, Q, not mean)
        ready = {k: v for k, v in tried.items() if v}
        if min(ready, key=lambda k: ready[k]["aicc"]) == best:
            return ready[best]


def leftover(model) -> tuple[float, np.ndarray]:
    """外れに規則性が残っていないかを調べる（リュング・ボックス検定のp値と、時点差ごとの相関）。"""
    e = model["errors"][model["m"] if model["order"][4] or model["order"][3] or model["order"][5] else 0:]
    e = e - e.mean()
    n, power = len(e), (e ** 2).sum()
    lags = min(max(10, 2 * model["m"]), n // 4)
    if power < 1e-12 or lags < 2:
        return 1.0, np.zeros(0)
    r = np.array([(e[k:] * e[:-k]).sum() / power for k in range(1, lags + 1)])
    q = n * (n + 2) * (r ** 2 / (n - np.arange(1, lags + 1))).sum()
    return float(chi2.sf(q, max(1, lags - model["size"]))), r


def analyzer(seasonal: bool, options: dict):
    """forecasting.run に渡す、1系列を予測する関数を作る。"""
    def analyze(y, m, steps, seed) -> dict | None:
        n, rng = len(y), np.random.default_rng(seed)
        origins = fc.split_origins(n, m, steps)
        if origins is None:
            return None
        choose, test = origins
        best = None
        for log in ([False, True] if np.nanmin(y) > 0 else [False]):
            z, back = (np.log(y), np.exp) if log else (y, lambda v: v)
            # 次数は、精度を測る期間より前のデータだけで選ぶ
            model = choose_order(fill(z[:test[0]], m), m if seasonal else 1, seasonal, options.get("order"), choose[0])
            if model is None:
                continue

            def at(o, model=model, z=z):
                known = fill(z[:o], m)
                again = fit(known, model["order"], model["m"], len(model["raw"]) > model["size"], model["raw"])
                return known, again or model
            loss = np.nanmean([fc.mae(y[o:o + steps], back(np.clip(forecast(*at(o), steps), -700, 700) if log else forecast(*at(o), steps))) for o in choose])
            if best is None or loss < best[0] * 0.99:
                best = loss, log, back, at
        if best is None:
            return None
        _, log, back, at = best
        rows = []
        for o in test:
            known, model = at(o)
            actual, guess = y[o:o + steps], back(forecast(known, model, steps))
            low, high = np.quantile(back(forecast(known, model, steps, rng)), [0.1, 0.9], axis=1)
            rows.append({"origin": o, "actual": actual, "guess": guess, "low": low, "high": high, "mae": fc.mae(actual, guess),
                         "simple": {k: fc.mae(actual, v) for k, v in fc.simple(y, o, steps, m).items()}})
        known, model = at(n)
        low, high = np.quantile(back(forecast(known, model, steps, rng, 2000)), [0.1, 0.9], axis=1)
        p, d, q, P, D, Q = model["order"]
        kind = f"({p},{d},{q})" + (f"({P},{D},{Q})[{m}]" if seasonal else "")
        kind += "・増え方つき" * (len(model["raw"]) > model["size"] and d + D == 1) + "・対数" * log
        return {"tests": rows, "forecast": back(forecast(known, model, steps)), "low": low, "high": high, "kind": kind,
                "shape": None, "percent": False, "model": model, "strength": cycle_strength(known, m), "season": m}
    return analyze


def explain(seasonal: bool):
    """係数の表と、外れに残った規則性の図をレポートに加える。"""
    def extra(report, shown, results, notes) -> None:
        checks = {k: leftover(r["model"]) for k, r in results.items()}
        bad = [k for k, (p, _) in checks.items() if p < 0.01]
        if bad:
            notes.append(f"予測の外れに規則性が残っています: {'、'.join(bad[:5])}。"
                         + ("ほかの変数の影響や、別の周期がないか確かめてください。" if seasonal else "周期があるなら sarima を試してください。"))
        cyclic = [k for k, r in results.items() if r["strength"] > 0.64]
        if not seasonal and cyclic:
            notes.append(f"はっきりした周期がある系列です: {'、'.join(cyclic[:5])}。arima は周期を扱わないため、sarima との比較を勧めます。")
        flat = [k for k, r in results.items() if not any(r["model"]["order"][3:])]
        if seasonal and flat:
            notes.append(f"周期の項が選ばれなかった系列があります: {'、'.join(flat[:5])}。周期がないなら arima で足ります。")
        rows = []
        for name, r in shown.items():
            parts = polynomials(r["model"]["raw"], r["model"]["order"], r["model"]["m"])[2]
            for word, values, sign in (("過去の値", parts[0], 1), ("過去の外れ", parts[1], -1),
                                       ("1周期おきの過去の値", parts[2], 1), ("1周期おきの過去の外れ", parts[3], -1)):
                gap = r["model"]["m"] if "周期" in word else 1
                rows += [[name, f"{word}（{(i + 1) * gap}時点前）", f"{sign * v:+.3f}"] for i, v in enumerate(values)]
        if rows:
            report.heading("選ばれた式の係数", "差を取った後の値に対する係数です。＋なら同じ向き、−なら逆向きに効きます。")
            report.table(["系列", "項", "係数"], rows)
        fig, axes = report.plt.subplots(len(shown), 1, figsize=(8, 1.9 * len(shown)), squeeze=False)
        for ax, (name, r) in zip(axes[:, 0], shown.items()):
            p, corr = checks[name]
            limit = 1.96 / np.sqrt(max(1, len(r["model"]["errors"])))
            ax.axhspan(-limit, limit, color="#e8e8e8", lw=0)
            ax.bar(range(1, len(corr) + 1), corr, width=0.5, color="#257de0")
            ax.set(ylim=(-0.5, 0.5))
            ax.set_title(f"{name}（p値 {p:.2g}）", loc="left", fontsize=10)
        axes[-1, 0].set_xlabel("何時点前の外れとの相関か")
        fig.tight_layout()
        report.figure(fig, "residual.png", "予測の外れに規則性が残っていないか",
                      "棒が灰色の帯に収まっていれば、規則性は使い切れています。大きくはみ出す時点差があれば、その間隔の動きを取りこぼしています。")
    return extra


def main(method: str, title: str, doc: str) -> None:
    seasonal, options = method == "sarima", {}

    def add(p):
        p.add_argument("--order", help="次数を自分で決めるとき。" + ("例: 1,1,1,0,1,1（p,d,q,P,D,Q）" if seasonal else "例: 1,1,1（p,d,q）"))

    def read(args):
        if args.order:
            try:
                order = tuple(int(v) for v in args.order.split(","))
            except ValueError:
                order = ()
            if len(order) != (6 if seasonal else 3) or min(order) < 0 or order[1] > 2 or max(order) > 5 or (seasonal and order[4] > 1):
                fc.ds.fail(f"--order は、0〜5の整数{6 if seasonal else 3}個をカンマで区切ってください（dは2まで" + ("、Dは1まで" if seasonal else "") + "）。")
            options["order"] = order if seasonal else (*order, 0, 0, 0)
    fc.run(method, title, doc, analyzer(seasonal, options), "required" if seasonal else False, add, read, explain(seasonal))
