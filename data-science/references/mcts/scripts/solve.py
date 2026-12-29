"""モンテカルロ木探索で、組み合わせが多すぎる問題の良い決め方を探す。

例: python solve.py places.csv --problem route --xy x,y --out results
    python solve.py jobs.csv --problem schedule --weight 重み --out results
    python solve.py --model my_game.py --out results --simulations 5000
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import decisions as dc  # noqa: E402
import ds_common as ds  # noqa: E402
import evaluation as ev  # noqa: E402

import pandas as pd  # noqa: E402

NOISE = (0.0, 0.05, 0.15)  # 試しに最後まで進めるとき、単純な決め方から外れる割合（毎回どれかを使う）
DEPTH = 10000   # これより長く続く問題は扱わない


class Search:
    """状態ごとに「何回試し、平均いくつだったか」をためながら、有望な枝を多く試す。"""

    def __init__(self, problem, explore: float | None, seed: int):
        self.problem, self.explore, self.random = problem, explore, random.Random(seed)
        self.nodes = {}                          # 状態 → {行動: [回数, 報酬の合計, 報酬の最大]}
        self.game = getattr(problem, "game", False)
        self.sure = not self.game  # 運も相手もなければ、平均ではなく最良の結果で比べる
        self.prefix = []                         # すでに決めた手
        scores = dc.compare(problem)             # 運のある問題では、最も良い単純な決め方で最後まで進める
        self.guide = problem.rules[max(scores, key=scores.get)] if scores else None
        self.low, self.high = math.inf, -math.inf  # これまでに見た結果の範囲
        self.best = -math.inf, []                # 1回の試行で出た最良の道筋
        self.runs = 0

    def draw(self, s, a):
        found = self.problem.step(s, a)
        if len(found) == 1:
            return found[0][1:]
        self.sure = False
        return self.random.choices(found, [f[0] for f in found])[0][1:]

    def choose(self, s):
        """平均の良さと、まだあまり試していないことの両方を見て、次に試す行動を選ぶ。"""
        node, sign = self.nodes[s], 1 if self.problem.player(s) == 0 else -1
        untried = [a for a, stat in node.items() if stat[0] == 0]
        if untried and not self.sure and not self.game:  # 運があると1回では比べられないため、試す手を少しずつ増やす
            tried = len(node) - len(untried)
            if tried <= math.sqrt(sum(stat[0] for stat in node.values())) / 2:
                first = self.guide(s) if self.guide else None
                return first if first in untried else self.random.choice(untried)
            node = {a: stat for a, stat in node.items() if stat[0]}
        elif untried:
            return self.random.choice(untried)
        good = {a: stat[2] if self.sure else stat[1] / stat[0] for a, stat in node.items()}
        # 良し悪しの幅を0〜1にそろえる。対戦では全体の結果の幅、それ以外では枝どうしの差を使う
        explore = self.explore if self.explore is not None else 1.2 if self.sure or self.game else 0.3
        width = self.high - self.low if self.game else max(good.values()) - min(good.values())
        total, width = math.log(sum(stat[0] for stat in node.values())), max(width, 1e-12)
        return max(node, key=lambda a: sign * good[a] / width + explore * math.sqrt(total / node[a][0]))

    def finish(self, s):
        """木の外は、くじ引きか、ときどき外れる単純な決め方で、最後まで進める。"""
        rules = list(self.problem.rules.values())
        rule = self.random.choice(rules) if rules and self.random.random() > 0.1 else None
        noise = self.random.choice(NOISE)
        if not self.sure and self.guide:
            rule, noise = self.guide, 0.0
        rewards, path = [], []
        for _ in range(DEPTH):
            options = self.problem.actions(s)
            if not options:
                return rewards, path
            a = self.random.choice(options) if rule is None or self.random.random() < noise else rule(s)
            path.append((s, a))
            s, r = self.draw(s, a)
            rewards.append(r)
        ds.fail("いつまでも終わらない問題です。残り回数を状態に含めて、必ず終わるようにしてください。")

    def run(self, root, before=0.0) -> None:
        """1回の試行: 選ぶ → 枝を1つ足す → 最後まで試す → 通った枝に結果を戻す。"""
        s, path, rewards = root, [], []
        while True:
            options = self.problem.actions(s)
            if not options:
                break
            new = s not in self.nodes
            if new:
                self.nodes[s] = {a: [0, 0.0, -math.inf] for a in options}
            a = self.choose(s)
            path.append((s, a))
            s, r = self.draw(s, a)
            rewards.append(r)
            if new:
                break
        tail, rest = self.finish(s)
        total = sum(tail)
        score = before + sum(rewards) + total
        self.low, self.high = min(self.low, score), max(self.high, score)
        if score > self.best[0]:
            self.best = score, self.prefix + path + rest
        for (state, a), r in zip(reversed(path), reversed(rewards)):
            total += r
            stat = self.nodes[state][a]
            stat[0] += 1
            stat[1] += total
            stat[2] = max(stat[2], total)
        self.runs += 1

    def ranking(self, s) -> list:
        """良い順の、(行動, 回数, 結果の目安)。運のない問題では最良の結果、それ以外では試した回数で比べる。"""
        if self.sure:
            return sorted(((a, n, top) for a, (n, _, top) in self.nodes[s].items() if n), key=lambda x: (-x[2], -x[1]))
        return sorted(((a, n, w / n) for a, (n, w, _) in self.nodes[s].items() if n), key=lambda x: -x[1])


def play(problem, search, simulations, deadline, seed):
    """1手ずつ、試行を重ねて決めていく。(道筋, 合計, 最初の手の比較表, 時間切れか) を返す。"""
    s, plan, total, first, late = problem.start(), [], 0.0, None, False
    while problem.actions(s):
        for _ in range(simulations if len(problem.actions(s)) > 1 else 1):
            if time.monotonic() > deadline and s in search.nodes:
                late = True
                break
            search.run(s, total)
        ranked = search.ranking(s)
        first = first or ranked
        a = ranked[0][0]
        plan.append((s, a))
        search.prefix = list(plan)
        s, r = search.draw(s, a)
        total += r
    return plan, total, first, late


def random_search(problem, runs, seed) -> float:
    """木を使わず、くじ引きだけで同じ回数を試したときの最良の結果。"""
    chance, best = random.Random(seed), -math.inf
    for _ in range(runs):
        s, total = problem.start(), 0.0
        while options := problem.actions(s):
            _, s, r = problem.step(s, chance.choice(options))[0]
            total += r
        best = max(best, total)
    return best


def main() -> None:
    p = dc.arguments(__doc__)
    p.add_argument("--simulations", type=int, default=4000, help="1手を決めるための試行の回数")
    p.add_argument("--seconds", type=float, default=60, help="探索にかける時間の上限（秒）")
    p.add_argument("--explore", type=float, help="あまり試していない手を試す度合い（既定: 1.2、運のある問題は0.3）")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.simulations < 10 or args.seconds <= 0 or (args.explore or 0) < 0:
        ds.fail("--simulations は10以上、--seconds は0より大きく、--explore は0以上にしてください。")
    problem, out = dc.load(args), Path(args.out)
    start, game = problem.start(), getattr(problem, "game", False)
    if not problem.actions(start):
        ds.fail("最初の状態で選べる行動がありません。")
    search = Search(problem, args.explore, args.seed)
    plan, total, first, late = play(problem, search, args.simulations, time.monotonic() + args.seconds, args.seed)
    uncertain = any(len(problem.step(s, a)) > 1 for s, a in plan)
    base, notes, sign = dc.compare(problem), [], -1 if problem.cost else 1
    out.mkdir(parents=True, exist_ok=True)

    rank, kind = ("結果の良い", "最良") if search.sure else ("試した回数の多い", "平均")
    lines_note = ""
    if game:
        a, n, mean = first[0]
        value = mean
        verdict = f"最初の手は「{problem.describe(start, a)}」を勧めます。試行の平均は{problem.show(mean)}です（先手から見た値）。"
        lines_note = "双方がこの探索で手を選んだ場合の進み方です。"
    elif uncertain:  # 同じ決め方を何度か通して、平均を見る
        totals, limit = [total], time.monotonic() + args.seconds / 2
        while len(totals) < 30 and time.monotonic() < limit:
            again = Search(problem, args.explore, args.seed + len(totals))
            totals.append(play(problem, again, max(50, args.simulations // 5), limit, 0)[1])
        value = sum(totals) / len(totals)
        error = (sum((t - value) ** 2 for t in totals) / max(1, len(totals) - 1) / len(totals)) ** 0.5
        verdict = f"平均の{problem.word}は約{problem.show(value)}でした（{len(totals)}回の試しの平均、誤差の目安 ±{ds.short(2 * error)}）。" + (
            dc.gain_text(problem, value, base) if base and abs(value - max(base.values())) > 2 * error else "単純な決め方との差は、はっきりしません。" if base else "")
        lines_note = "1回の試しの例です。実際には、結果を見てから次の手を探索し直します。"
    else:
        if search.best[0] > total + 1e-9:  # 試行の途中で出た、より良い道筋を採用する
            total, plan = search.best
        if hasattr(problem, "polish"):  # 経路は、最後に無駄な遠回りを直す
            found = total
            total, plan = problem.polish(plan)
            if total > found + 1e-9:
                notes.append(f"探索で見つけた順番（{problem.show(found)}）を、区間の向きを入れ替えて{problem.show(total)}まで縮めました。")
        value = total
        base["くじ引きだけで同じ回数を試した最良"] = random_search(problem, min(search.runs, 20000), args.seed)
        verdict = f"{problem.word}が{problem.show(value)}の決め方が見つかりました。" + dc.gain_text(problem, value, base)
    try:  # 小さな問題なら、厳密な答えと比べる
        best = dc.exact(problem, 60000)[0][start][0]
        same = abs(best - value) <= 1e-6 * max(1, abs(best))
        if game or uncertain:
            notes.append(f"小さな問題なので厳密に計算したところ、最善を尽くした場合の値は{problem.show(best)}でした。dynamic-programming で正確に決められます。")
        else:
            verdict += "厳密に計算した最善の答えと一致しました。" if same else f"厳密に計算した最善は{problem.show(best)}で、まだ差があります。dynamic-programming を使ってください。"
    except dc.TooLarge:
        best = None
        if not game and not uncertain:
            notes.append("見つかった中で最も良い決め方です。これより良いものがないことは、確かめられていません。")
    if late:
        notes.append(f"時間の上限（{args.seconds:g}秒）に達し、途中から試行を減らしました。--seconds を増やすと良くなることがあります。")

    lines = [problem.describe(s, a) for s, a in plan]
    pd.DataFrame({"順番": range(1, len(plan) + 1), "決めたこと": lines}).to_csv(out / "plan.csv", index=False, encoding="utf-8-sig")
    (out / "metrics.json").write_text(json.dumps(
        {"verdict": verdict, "value": sign * value, "rules": {k: sign * v for k, v in base.items()}, "exact": None if best is None else sign * best,
         "simulations": search.runs, "states": len(search.nodes), "plan": lines, "notes": notes,
         "first": [[problem.describe(start, a), n, sign * m] for a, n, m in first[:50]]}, ensure_ascii=False, indent=1), encoding="utf-8")

    print("判定:", verdict)
    print(f"  試行 {search.runs:,}回 / 木に入れた状態 {len(search.nodes):,}")
    for name, v in base.items():
        print(f"  比較: {name} {problem.show(v)}")
    print(f"最初の手の候補（{rank}順）:")
    for a, n, mean in first[:3]:
        print(f"  {problem.describe(start, a)}: {n}回、{kind} {problem.show(mean)}")
    print("決め方:" if not lines_note else f"決め方（{lines_note}）:")
    for line in lines[:20]:
        print(" ", line)
    if len(lines) > 20:
        print(f"  ほか{len(lines) - 20}件は plan.csv を参照")
    for note in notes:
        print("注意:", note)

    report = ev.Report(out, "モンテカルロ木探索 解析結果", dc.meta(args, problem))
    if base:
        report.heading("単純な決め方との比較")
        report.table(["決め方", problem.word], [["モンテカルロ木探索", problem.show(value)], *([k, problem.show(v)] for k, v in base.items()),
                                              *([["厳密な最善", problem.show(best)]] if best is not None else [])])
    dc.draw_plan(report, problem, plan)
    top = first[:12][::-1]
    fig, ax = report.plt.subplots(figsize=(8, 0.36 * len(top) + 1))
    ax.barh([problem.describe(start, a)[:30] for a, _, _ in top], [n for _, n, _ in top], color=ds.BLUE, height=0.6)
    ax.set_xlabel("試した回数")
    report.figure(fig, "first.png", "最初の手を、どれだけ試したか", "有望な手ほど、多く試されます。1つに集中していれば、はっきり良い手です。同じくらいなら、どれを選んでも大差ありません。")
    report.heading("決め方", lines_note)
    report.table(["順番", "決めたこと"], [[i + 1, line] for i, line in enumerate(lines)][:200])
    report.write(verdict, notes, {k: v for k, v in vars(args).items() if v not in (None, 0.0, False, args.out)})


if __name__ == "__main__":
    main()
