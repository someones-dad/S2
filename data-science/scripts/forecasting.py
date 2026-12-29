"""時系列のこの先を予測する手法で共有する、バックテスト・判定・レポート。

各手法は、1系列を予測する関数 analyze(y, m, steps, seed) を run() に渡す。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import ds_common as ds
import evaluation as ev

import numpy as np
import pandas as pd

sys.path.insert(1, str(ds.REFERENCES / "data-conversion" / "scripts"))
from series import label  # noqa: E402

LIMIT = 3000               # これより古い時点は使わない
FOLDS = 12


def mae(actual, guess) -> float:
    return float(np.nanmean(np.abs(actual - guess))) if np.isfinite(actual).any() else np.nan


def split_origins(n, m, steps):
    """過去に立つ時点を、型を選ぶための前半と、精度を測るための後半に分ける。短すぎれば None。"""
    folds = min((n - max(20, 2 * m)) // steps, FOLDS)
    if folds < 2:
        return None
    origins = [n - steps * (folds - i) for i in range(folds)]
    return origins[:folds // 2], origins[folds // 2:]


def simple(y, origin, steps, m) -> dict:
    """比べる相手になる、単純な予測。"""
    past = y[:origin]
    last = past[np.isfinite(past)][-1]
    found = {"直前の値をそのまま使う": np.full(steps, last)}
    if m > 1 and origin >= m:
        cycle = past[-m:]
        found["1周期前の値をそのまま使う"] = np.where(np.isfinite(cycle), cycle, last)[np.arange(steps) % m]
    return found


def run(method, title, doc, analyze, seasonal=True, options=None, prepare=None, extra=None) -> None:
    """データを読み、全系列を予測して評価する。

    analyze は {"tests", "forecast", "low", "high", "kind"（型の説明）, "shape"（1周期の形。なければNone）, "percent"} を返す。
    seasonal=False の手法には、周期なし（m=1）で渡す。周期の目安は、比べる相手の「1周期前の値」にだけ使う。
    extra(report, results, notes, names_of) は、手法ごとの図や注意を加える。
    """
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="convert.py の出力フォルダ")
    p.add_argument("--out", required=True, help="結果を保存するフォルダ")
    p.add_argument("--steps", type=int, help="何時点先まで予測するか")
    p.add_argument("--season", type=int, help="1周期の時点数（日次の1週間なら7）。1なら周期なし。省略すると間隔から決める")
    p.add_argument("--seed", type=int, default=42)
    if options:
        options(p)
    args = p.parse_args()
    if prepare:
        prepare(args)

    data, out = Path(args.data), Path(args.out)
    meta, X, _, _, _ = ev.load_prepared(data, method)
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
    if seasonal == "required" and m < 2:
        ds.fail(f"{title}には周期が必要です。--season で1周期の時点数を指定するか、データの期間を延ばしてください。周期がなければ arima を使います。")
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
    if m == 1 and not args.season and seasonal:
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
    (out / "metrics.json").write_text(json.dumps(
        {"verdict": verdict, "mae": ours, "baselines": base, "wins": wins, "comparisons": total, "coverage_80": covered,
         "steps": steps, "season": m, "models": {k: r["kind"] for k, r in results.items()}, "notes": notes},
        ensure_ascii=False, indent=1), encoding="utf-8")

    print("判定:", verdict)
    print(f"  MAE（平均的なずれ）: {ds.short(ours)} 基準: " + " / ".join(f"{k} {ds.short(v)}" for k, v in base.items()))
    print(f"  80%の幅に実際の値が入った割合: {covered:.0%}")
    print(f"予測: {future[0]} 〜 {future[-1]}（{steps}時点）/ 周期 {f'{m}時点' if m > 1 else 'なし'}")
    for k, r in list(results.items())[:8]:
        recent = r["y"][-steps:]
        change = f"、直近{steps}時点の平均 {ds.short(np.nanmean(recent))}" if np.isfinite(recent).any() else ""
        print(f"  {k}: 予測の平均 {ds.short(r['forecast'].mean())}{change} / 最後の時点 {ds.short(r['forecast'][-1])}"
              f"（{ds.short(r['low'][-1])}〜{ds.short(r['high'][-1])}）/ 型: {r["kind"]}")
    if len(results) > 8:
        print(f"  ほか{len(results) - 8}系列は forecast.csv を参照")
    report = ev.Report(out, f"{title} 解析結果", meta)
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
    cyclic = [(k, r) for k, r in shown if r["shape"] is not None]
    if cyclic:
        columns = min(3, len(cyclic))
        rows = -(-len(cyclic) // columns)
        fig, axes = report.plt.subplots(rows, columns, figsize=(3 * columns + 1.5, 2.8 * rows), squeeze=False)
        for ax in axes.flat[len(cyclic):]:
            ax.axis("off")
        for ax, (k, r) in zip(axes.flat, cyclic):
            ax.bar(range(m), r["shape"], color=ds.BLUE, width=0.7)
            ax.axhline(0, color=ds.SUB, lw=1)
            ax.set_title(k + ("（%）" if r["percent"] else ""), loc="left", fontsize=11)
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
    if extra:
        extra(report, dict(shown), results, notes)
    for note in notes:
        print("注意:", note)
    report.write(verdict, notes, {"予測の長さ": f"{steps}時点", "1周期": f"{m}時点" if m > 1 else "なし",
                                  **{f"型（{k}）": r["kind"] for k, r in shown}})

