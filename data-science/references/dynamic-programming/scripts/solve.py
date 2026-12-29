"""動的計画法で、順に決めていく問題の最善の決め方を、もれなく調べて求める。

例: python solve.py demand.csv --problem inventory --order-cost 3000 --hold-cost 10 --short-cost 200 --out results
    python solve.py gains.csv --problem allocate --budget 100 --out results
    python solve.py --model my_problem.py --out results
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import decisions as dc  # noqa: E402
import ds_common as ds  # noqa: E402
import evaluation as ev  # noqa: E402

import pandas as pd  # noqa: E402


def count_paths(problem, best) -> int:
    """最後まで決める組み合わせの総数（全部試した場合の数）。best は、後の状態ほど先に並んでいる。"""
    ways = {}
    for s in best:
        options = problem.actions(s)
        ways[s] = sum(ways[t] for a in options for _, t, _ in problem.step(s, a)) if options else 1
    return ways[problem.start()]


def main() -> None:
    p = dc.arguments(__doc__)
    p.add_argument("--limit", type=int, default=400000, help="調べる状態の数の上限")
    args = p.parse_args()
    problem, out = dc.load(args), Path(args.out)
    try:
        best, moves = dc.exact(problem, args.limit)
    except dc.TooLarge:
        ds.fail(f"状態の数が上限（{args.limit:,}）を超えます。発注や配分の単位を粗くするか、件数を減らすか、近似でよければ mcts を使ってください。")
    if len(best) < 2:
        ds.fail("最初の状態で選べる行動がありません。")
    out.mkdir(parents=True, exist_ok=True)
    value, base = best[problem.start()][0], dc.compare(problem)
    ways = count_paths(problem, best)

    # 最も起こりやすい展開をたどる
    s, plan, uncertain = problem.start(), [], False
    while best[s][1] is not None:
        a = best[s][1]
        found = problem.step(s, a)
        uncertain |= len(found) > 1
        plan.append((s, a))
        s = max(found, key=lambda x: x[0])[1]
    game = getattr(problem, "game", False)
    word = "双方が最善を尽くした場合の結果" if game else ("平均の" if uncertain else "") + problem.word
    verdict = f"最善の決め方が求まりました。{word}は{problem.show(value)}{'（先手から見た値）' if game else ''}です。" + dc.gain_text(problem, value, base)
    notes = []
    if uncertain:
        notes.append("結果にばらつきがある問題です。下の計画は、最も起こりやすい展開をたどった例です。実際には、その時の状態を policy.csv で引いて決めます。")
    if not game:
        notes.append("最善なのは、渡した数字と条件のもとでの話です。費用や需要の見積もりが違えば、最善の決め方も変わります。")

    lines = [problem.describe(s, a) for s, a in plan]
    pd.DataFrame({"順番": range(1, len(plan) + 1), "決めたこと": lines, "ここから先の合計": [(-1 if problem.cost else 1) * best[s][0] for s, _ in plan]}
                 ).to_csv(out / "plan.csv", index=False, encoding="utf-8-sig")
    rows = [(str(s), problem.describe(s, a), (-1 if problem.cost else 1) * v) for s, (v, a) in reversed(list(best.items())) if a is not None]
    pd.DataFrame(rows[:200000], columns=["状態", "最善の行動", "ここから先の合計"]).to_csv(out / "policy.csv", index=False, encoding="utf-8-sig")
    sign = -1 if problem.cost else 1
    (out / "metrics.json").write_text(json.dumps(
        {"verdict": verdict, "value": sign * value, "rules": {k: sign * v for k, v in base.items()}, "states": len(best), "moves": moves,
         "combinations": str(ways), "plan": lines, "notes": notes}, ensure_ascii=False, indent=1), encoding="utf-8")

    many = f"{ways:,}" if ways < 1e9 else f"約10の{len(str(ways)) - 1}乗"
    print("判定:", verdict)
    print(f"  調べた量: 状態{len(best):,}・行動{moves:,}（全ての組み合わせは{many}通り）")
    for name, v in base.items():
        print(f"  比較: {name} {problem.show(v)}")
    for line in lines[:20]:
        print(" ", line)
    if len(lines) > 20:
        print(f"  ほか{len(lines) - 20}件は plan.csv を参照")
    for note in notes:
        print("注意:", note)

    report = ev.Report(out, "動的計画法 解析結果", dc.meta(args, problem))
    if base:
        report.heading("単純な決め方との比較")
        report.table(["決め方", word], [["動的計画法（最善）", problem.show(value)], *([k, problem.show(v)] for k, v in base.items())])
    dc.draw_plan(report, problem, plan)
    report.heading("決め方", "最も起こりやすい展開をたどった例です。" if uncertain else "")
    report.table(["順番", "決めたこと", "ここから先の合計"], [[i + 1, line, problem.show(best[s][0])] for i, (line, (s, _)) in enumerate(zip(lines, plan))][:200])
    report.heading("調べた量", "同じ状態の計算を使い回すため、全ての組み合わせを試さずに、もれなく比べられます。")
    report.table(["項目", "数"], [["調べた状態", f"{len(best):,}"], ["調べた行動", f"{moves:,}"], ["全ての組み合わせ", f"{many}通り"]])
    report.write(verdict, notes, {k: v for k, v in vars(args).items() if v not in (None, 0.0, False, args.out)})


if __name__ == "__main__":
    main()
