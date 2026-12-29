"""時系列の水準・傾向・周期を追いかけ、この先の値を幅つきで予測する。

過去の時点に立って先を予測し、実際と比べることを繰り返して（バックテスト）、精度を確かめる。

例: python train.py --data prepared --out results
    python train.py --data prepared --out results --steps 30 --season 7
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(1, str(ROOT / "references" / "data-conversion" / "scripts"))
import ds_common as ds  # noqa: E402
import evaluation as ev  # noqa: E402
from series import label  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ALPHA = [0.01, 0.03, 0.08, 0.15, 0.3, 0.5, 0.8, 0.95]  # 水準をどれだけ新しい値に寄せるか
BETA = [0.02, 0.1, 0.3]    # 傾向（alphaに対する比）
PHI = [0.9, 0.98]          # 傾向を1時点ごとにどれだけ弱めるか
GAMMA = [0.0, 0.05, 0.15, 0.4]  # 周期の形
LIMIT = 3000               # これより古い時点は使わない
FOLDS = 12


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


def simple(y, origin, steps, m) -> dict:
    """比べる相手になる、単純な予測。"""
    past = y[:origin]
    last = past[np.isfinite(past)][-1]
    found = {"直前の値をそのまま使う": np.full(steps, last)}
    if m > 1 and origin >= m:
        cycle = past[-m:]
        found["1周期前の値をそのまま使う"] = np.where(np.isfinite(cycle), cycle, last)[np.arange(steps) % m]
    return found


def analyze(y, m, steps, seed) -> dict | None:
    """1系列について、型を選び、バックテストし、この先を予測する。"""
    n, rng = len(y), np.random.default_rng(seed)
    need = max(20, 2 * m)
    folds = min((n - need) // steps, FOLDS)
    if folds < 2:
        return None
    origins = [n - steps * (folds - i) for i in range(folds)]
    choose, test = origins[:folds // 2], origins[folds // 2:]
    logs = [False, True] if np.nanmin(y) > 0 else [False]

    def mae(actual, guess):
        return float(np.nanmean(np.abs(actual - guess))) if np.isfinite(actual).any() else np.nan

    best = None
    for season, trend, log in product([False, True] if m > 1 else [False], [False, True], logs):
        states = smooth(np.log(y) if log else y, m if season else 1, trend, {*origins, n})
        back = np.exp if log else lambda v: v
        loss = np.nanmean([mae(y[o:o + steps], back(project(states[o], steps))) for o in choose])
        if best is None or loss < best["loss"] * 0.99:  # 差が1%未満なら、単純な型を残す
            best = {"loss": loss, "states": states, "back": back, "season": season, "trend": trend, "log": log}
    states, back = best.pop("states"), best.pop("back")
    rows = []
    for o in test:
        actual, guess = y[o:o + steps], back(project(states[o], steps))
        low, high = np.quantile(back(project(states[o], steps, rng)), [0.1, 0.9], axis=1)
        rows.append({"origin": o, "actual": actual, "guess": guess, "low": low, "high": high,
                     "mae": mae(actual, guess), "simple": {k: mae(actual, v) for k, v in simple(y, o, steps, m).items()}})
    low, high = np.quantile(back(project(states[n], steps, rng, 2000)), [0.1, 0.9], axis=1)
    return {**best, "tests": rows, "forecast": back(project(states[n], steps)), "low": low, "high": high, "state": states[n]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="convert.py の出力フォルダ")
    p.add_argument("--out", required=True, help="結果を保存するフォルダ")
    p.add_argument("--steps", type=int, help="何時点先まで予測するか")
    p.add_argument("--season", type=int, help="1周期の時点数（日次の1週間なら7）。1なら周期なし。省略すると間隔から決める")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    data, out = Path(args.data), Path(args.out)
    meta, X, _, _, _ = ev.load_prepared(data, "holt-winters")
    ev.prepare_out(data, out)
    if (args.steps is not None and args.steps < 1) or (args.season is not None and args.season < 1):
        ds.fail("--steps と --season は1以上にしてください。")
    notes, dropped = [], max(0, len(X) - LIMIT)
    X, names, time = X[dropped:], meta["feature_names"], meta["time"]
    if dropped:
        notes.append(f"古い{dropped}時点は使わず、直近{LIMIT}時点で計算しました。")
    m = args.season or meta["season"] or 1
    wanted = args.steps or {7: 14, 5: 10, 12: 6, 52: 8}.get(m, m if 1 < m <= 48 else 10)
    if m > 1 and len(X) < 2 * m + 2 * (args.steps or 1):
        if args.season:
            ds.fail(f"周期{m}を使うには、少なくとも2周期と予測2回分のデータが必要です（{len(X)}時点しかありません）。")
        notes.append(f"データが{len(X)}時点と短く、周期（{m}時点）を確かめられないため、周期なしで計算しました。")
        m = 1
    room = len(X) - max(20, 2 * m)
    if args.steps and room // args.steps < 2:
        ds.fail(f"{args.steps}時点先の予測を確かめるには、データが足りません。--steps を{max(1, room // 2)}以下にしてください。")
    steps = args.steps or max(1, min(wanted, room // 4 if room >= 4 else room // 2))

    results, skipped = {}, []
    for j, name in enumerate(names):
        y = X[:, j]
        first = int(np.isfinite(y).argmax())
        found = analyze(y[first:], m, steps, args.seed)
        if found is None:
            skipped.append(name)
        else:
            results[name] = {**found, "y": y, "first": first}
    if not results:
        ds.fail("バックテストに必要な長さのある系列がありません。--steps を小さくするか、期間を延ばしてください。")
    if skipped:
        notes.append(f"短すぎる{len(skipped)}系列は予測しませんでした: {'、'.join(skipped[:5])}")

    # 単純な予測と比べる
    everything = [t for r in results.values() for t in r["tests"] if np.isfinite(t["mae"])]
    if not everything:
        ds.fail("バックテストの期間に実際の値がなく、精度を確かめられません。")
    rivals = [k for k in everything[0]["simple"] if all(k in t["simple"] for t in everything)]
    ours, base = np.mean([t["mae"] for t in everything]), {k: np.mean([t["simple"][k] for t in everything]) for k in rivals}
    rival = min(base, key=base.get)
    wins, total = sum(t["mae"] < t["simple"][rival] for t in everything), len(everything)
    gain = 1 - ours / base[rival] if base[rival] > 0 else 0.0
    record = f"過去{total}回の予測のうち{wins}回で上回りました"
    if gain <= 0:
        verdict = f"単純な予測（{rival}）を上回れませんでした。この予測は使わず、単純な予測で足りるか、別の手法を検討してください。"
    elif total < 5:
        verdict = f"単純な予測（{rival}）より誤差が{gain:.0%}小さく、{record}。ただし、確かめられた回数が少なく、参考にとどまります。"
    elif wins / total < 0.7:
        verdict = f"単純な予測（{rival}）より誤差が{gain:.0%}小さいものの、上回ったのは過去{total}回のうち{wins}回です。差は確かとは言えません。"
    else:
        verdict = f"単純な予測（{rival}）より誤差が{gain:.0%}小さく、{record}。"
    inside = np.concatenate([((t["low"] <= t["actual"]) & (t["actual"] <= t["high"]))[np.isfinite(t["actual"])] for t in everything])
    covered = float(inside.mean())
    if covered < 0.65:
        notes.append(f"80%の幅に、実際の値が{covered:.0%}しか入りませんでした。表示された幅より大きく外れる可能性があります。")
    if m == 1 and not args.season:
        notes.append("周期を使っていません。曜日や季節の繰り返しがあるなら、--season で1周期の時点数を指定してください。")
    behind = [k for k, r in results.items() if np.isnan(r["y"][-1])]
    if behind:
        notes.append(f"最後の時点の値がない系列があります: {'、'.join(behind[:5])}。終了した系列なら除いてください。")

    n = len(X)
    future = label(time, dropped + np.arange(n, n + steps))
    past = label(time, dropped + np.arange(n))
    pd.concat([pd.DataFrame({"系列": k, "時点": future, "予測": r["forecast"], "80%の幅（下）": r["low"], "80%の幅（上）": r["high"]})
               for k, r in results.items()]).to_csv(out / "forecast.csv", index=False, encoding="utf-8-sig")
    pd.concat([pd.DataFrame({"系列": k, "時点": [past[r["first"] + t["origin"] + h] for h in range(steps)], "何時点先か": range(1, steps + 1),
                             "実際": t["actual"], "予測": t["guess"]})
               for k, r in results.items() for t in r["tests"]]).to_csv(out / "backtest.csv", index=False, encoding="utf-8-sig")
    kind = lambda r: "水準" + "＋傾向" * r["trend"] + "＋周期" * r["season"] + "（比率で変動）" * r["log"]  # noqa: E731
    (out / "metrics.json").write_text(json.dumps(
        {"verdict": verdict, "mae": ours, "baselines": base, "wins": wins, "comparisons": total, "coverage_80": covered,
         "steps": steps, "season": m, "models": {k: kind(r) for k, r in results.items()}, "notes": notes},
        ensure_ascii=False, indent=1), encoding="utf-8")

    print("判定:", verdict)
    print(f"  MAE（平均的なずれ）: {ds.short(ours)} 基準: " + " / ".join(f"{k} {ds.short(v)}" for k, v in base.items()))
    print(f"  80%の幅に実際の値が入った割合: {covered:.0%}")
    print(f"予測: {future[0]} 〜 {future[-1]}（{steps}時点）/ 周期 {f'{m}時点' if m > 1 else 'なし'}")
    for k, r in list(results.items())[:8]:
        recent = r["y"][-steps:]
        change = f"、直近{steps}時点の平均 {ds.short(np.nanmean(recent))}" if np.isfinite(recent).any() else ""
        print(f"  {k}: 予測の平均 {ds.short(r['forecast'].mean())}{change} / 最後の時点 {ds.short(r['forecast'][-1])}"
              f"（{ds.short(r['low'][-1])}〜{ds.short(r['high'][-1])}）/ 型: {kind(r)}")
    if len(results) > 8:
        print(f"  ほか{len(results) - 8}系列は forecast.csv を参照")
    for note in notes:
        print("注意:", note)

    report = ev.Report(out, "Holt-Winters法 解析結果", meta)
    report.heading("過去にさかのぼって確かめた精度", f"過去の時点に立ち、その時点までのデータだけで{steps}時点先まで予測して、実際と比べました（{total}回）。"
                   "型は、これより前の期間で選んでいます。")
    report.table(["予測の方法", "MAE（平均的なずれ・小さいほど良い）"],
                 [["この手法", ds.short(ours)], *([k, ds.short(v)] for k, v in base.items())])
    shown = list(results.items())[:6]
    span = max(4 * m, 5 * steps, 30)
    ticks = np.unique(np.linspace(max(0, n - span), n + steps - 1, 6).astype(int))
    names_of = past + future
    fig, axes = report.plt.subplots(len(shown), 1, figsize=(9, 2.9 * len(shown)), squeeze=False)
    for ax, (k, r) in zip(axes[:, 0], shown):
        at = np.arange(max(0, n - span), n)
        ax.plot(at, r["y"][at], color=ds.SUB, lw=1.3, label="実際")
        for i, t in enumerate(r["tests"]):
            where = r["first"] + t["origin"] + np.arange(steps)
            keep = where >= at[0]
            ax.plot(where[keep], t["guess"][keep], color=ds.ORANGE, lw=1.5, label="過去に立った予測" if i == len(r["tests"]) - 1 else None)
        x = np.arange(n, n + steps)
        ax.fill_between(x, r["low"], r["high"], color="#cce3fd", lw=0, label="80%の幅")
        ax.plot(x, r["forecast"], color=ds.BLUE, lw=2, marker="o" if steps < 3 else None, label="この先の予測")
        ax.set_title(k, loc="left", fontsize=11)
        ax.set_xticks(ticks, [str(names_of[i]) for i in ticks], fontsize=8)
    axes[0, 0].legend(ncols=4, fontsize=9, frameon=False, loc="lower right", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    report.figure(fig, "forecast.png", "この先の予測" + ("（先頭の6系列）" if len(results) > 6 else ""),
                  "青い帯には、これまでと同じ動きが続けば10回中8回ほど実際の値が入ります。オレンジは、過去の時点に立って予測し直したものです。灰色に近いほど正確です。")
    cyclic = [(k, r) for k, r in shown if r["season"]]
    if cyclic:
        columns = min(3, len(cyclic))
        rows = -(-len(cyclic) // columns)
        fig, axes = report.plt.subplots(rows, columns, figsize=(3 * columns + 1.5, 2.8 * rows), squeeze=False)
        for ax in axes.flat[len(cyclic):]:
            ax.axis("off")
        for ax, (k, r) in zip(axes.flat, cyclic):
            shape = (np.exp(r["state"]["season"]) - 1) * 100 if r["log"] else r["state"]["season"]
            ax.bar(range(m), shape, color=ds.BLUE, width=0.7)
            ax.axhline(0, color=ds.SUB, lw=1)
            ax.set_title(k + ("（%）" if r["log"] else ""), loc="left", fontsize=11)
            if m <= 12:
                words = label(time, dropped + np.arange(n, n + m))
                if time["unit"] in ("business", "second") and m in (5, 7) and time.get("step") in (1, 86400):
                    words = ["月火水木金土日"[pd.Timestamp(w).day_of_week] for w in words]
                elif time["unit"] == "month":
                    words = [str(pd.Timestamp(w).month) for w in words]
                else:
                    words = range(1, m + 1)
                ax.set_xticks(range(m), words)
        fig.tight_layout()
        report.figure(fig, "season.png", "1周期の形", "水準からの上下です。最新の状態を、予測の最初の時点から順に並べています。")
    report.write(verdict, notes, {"予測の長さ": f"{steps}時点", "1周期": f"{m}時点" if m > 1 else "なし",
                                  **{f"型（{k}）": kind(r) for k, r in shown}})


if __name__ == "__main__":
    main()
