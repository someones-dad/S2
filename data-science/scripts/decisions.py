"""「順に決めていく問題」の共通部品。動的計画法とモンテカルロ木探索が、同じ問題の定義を使う。

問題は次の関数で表す。自分で書いた .py も --model で渡せる（見本: examples/custom_model.py）。
  start()            最初の状態。状態はタプルや数など、辞書のキーに使える値にする
  actions(s)         状態sで選べる行動のリスト。空なら終わり
  step(s, a)         [(確率, 次の状態, 報酬), ...]。費用は負の報酬にする
  player(s)          省略可。対戦なら、手番が先手（報酬を大きくしたい側）で0、後手で1
  describe(s, a)     省略可。行動の説明
"""
from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path

import ds_common as ds

import numpy as np
import pandas as pd


class Problem:
    title, cost, unit, total = "", False, "", ""  # cost=True なら、報酬の符号を変えて「費用」として示す

    def __init__(self):
        self.rules = {}  # 比べる相手になる、単純な決め方 {名前: 状態→行動}

    def player(self, s):
        return 0

    def describe(self, s, a):
        return str(a)

    def show(self, value) -> str:
        value = -value if self.cost else value
        return ds.short(value + 0.0) + self.unit

    @property
    def word(self):
        return self.total or ("合計の費用" if self.cost else "合計の成果")


def numbers(df, name) -> np.ndarray:
    if name not in df:
        ds.fail(f"列「{name}」がありません。列: {', '.join(map(str, df.columns))}")
    values = pd.to_numeric(df[name], errors="coerce").to_numpy(float)
    if not np.isfinite(values).all():
        ds.fail(f"列「{name}」に、欠損か数値でない値が{int((~np.isfinite(values)).sum())}件あります。")
    return values


def labels(df, name) -> list[str]:
    if name and name not in df:
        ds.fail(f"列「{name}」がありません。列: {', '.join(map(str, df.columns))}")
    found = df[name] if name else df.iloc[:, 0]
    if found.astype(str).duplicated().any():
        ds.fail(f"「{found.name}」に同じ名前が複数あります。1行に1つの名前にしてください。")
    return found.astype(str).tolist()


class Inventory(Problem):
    """期ごとの発注量を決め、発注・保管・欠品の費用の合計を最小にする。"""
    title, cost = "発注計画", True

    def __init__(self, df, a):
        super().__init__()
        self.demand = numbers(df, a.demand or "需要")
        if (self.demand < 0).any():
            ds.fail("需要に負の値があります。")
        self.names = df[a.name].astype(str).tolist() if a.name else [f"{i + 1}期" for i in range(len(df))]
        top = float(self.demand.max())
        self.capacity = a.capacity or 4 * top
        self.lot = a.lot or max(1.0, float(f"{self.capacity / 40:.1g}"))
        if min(a.order_cost, a.unit_cost, a.hold_cost, a.short_cost, a.spread, a.stock) < 0 or self.lot <= 0 or self.capacity <= 0:
            ds.fail("費用・在庫・発注単位には、0以上の値を指定してください。")
        if a.stock > self.capacity:
            ds.fail("最初の在庫が、在庫の上限を超えています。")
        self.a, self.digits = a, 0 if (self.demand % 1 == 0).all() else 2
        offsets, weight = np.polynomial.hermite_e.hermegauss(5)  # 需要のぶれを5通りの値で代表させる
        self.cases = [(float(w), float(z) * a.spread) for z, w in zip(offsets, weight / weight.sum())] if a.spread else [(1.0, 0.0)]
        look = lambda s, k: self.need(s, self.demand[s[0]:s[0] + k].sum())  # noqa: E731
        self.rules["毎期、その期の分だけ発注"] = lambda s: look(s, 1)
        period = max(1, round(math.sqrt(2 * a.order_cost / max(a.hold_cost * self.demand.mean(), 1e-9)))) if self.demand.mean() else 1
        if 1 < period < len(self.demand):
            self.rules[f"なくなるたびに{period}期分をまとめて発注"] = lambda s: look(s, period) if s[1] < self.demand[s[0]] else 0.0

    def need(self, s, target):
        room = math.floor((self.capacity - s[1]) / self.lot + 1e-9)
        return self.lot * min(room, max(0, math.ceil((target - s[1]) / self.lot - 1e-9)))

    def start(self):
        return (0, round(float(self.a.stock), 6))

    def actions(self, s):
        if s[0] >= len(self.demand):
            return []
        return [self.lot * k for k in range(math.floor((self.capacity - s[1]) / self.lot + 1e-9) + 1)]

    def step(self, s, q):
        t, stock = s
        base, out = (self.a.order_cost if q else 0) + self.a.unit_cost * q, []
        for p, shift in self.cases:
            left = stock + q - max(0.0, round(self.demand[t] + shift, self.digits))
            out.append((p, (t + 1, round(max(0.0, left), 6)), -(base + self.a.hold_cost * max(0, left) + self.a.short_cost * max(0, -left))))
        return out

    def describe(self, s, q):
        return f"{self.names[s[0]]}: {q:g}個を発注（在庫 {s[1]:g}、需要 {self.demand[s[0]]:g}）"


class Allocate(Problem):
    """対象ごとに「いくら配るとどれだけ成果が出るか」の表から、予算の配り方を決める。"""
    title = "配分"

    def __init__(self, df, a):
        super().__init__()
        self.names, table, self.amounts = labels(df, a.name), {}, None
        for c in df.columns:
            try:
                amount = float(str(c).replace(",", ""))
            except ValueError:
                continue
            table[amount] = numbers(df, c)
        if len(table) < 2:
            ds.fail("列名が配る量（0, 10, 20 など）、値が成果の表を渡してください。")
        table.setdefault(0.0, np.zeros(len(df)))
        self.amounts = sorted(table)
        self.gain = np.array([table[v] for v in self.amounts]).T
        if a.budget is None or a.budget < 0:
            ds.fail("--budget で、配る合計を0以上で指定してください。")
        self.budget = a.budget
        self.rules["均等に配る"] = lambda s: max(v for v in self.amounts if v <= min(s[1], self.budget / len(self.names)) + 1e-9)
        plan, left = [0] * len(self.names), self.budget
        while True:  # 1単位あたりの伸びが最も大きいところから順に増やす
            best = max(((self.gain[i, k + 1] - self.gain[i, k]) / (self.amounts[k + 1] - self.amounts[k]), i) if k + 1 < len(self.amounts)
                       and self.amounts[k + 1] - self.amounts[k] <= left + 1e-9 else (0, i) for i, k in enumerate(plan))
            if best[0] <= 0:
                break
            i = best[1]
            left -= self.amounts[plan[i] + 1] - self.amounts[plan[i]]
            plan[i] += 1
        self.rules["伸びの大きいところから順に増やす"] = lambda s: max(v for v in self.amounts if v <= min(s[1], self.amounts[plan[s[0]]]) + 1e-9)

    def start(self):
        return (0, float(self.budget))

    def actions(self, s):
        return [v for v in self.amounts if v <= s[1] + 1e-9] if s[0] < len(self.names) else []

    def step(self, s, v):
        return [(1.0, (s[0] + 1, round(s[1] - v, 6)), float(self.gain[s[0], self.amounts.index(v)]))]

    def describe(self, s, v):
        return f"{self.names[s[0]]}: {v:g}を配る（成果 {self.gain[s[0], self.amounts.index(v)]:g}）"


class Schedule(Problem):
    """仕事の順番を決め、「重み × 遅れ」の合計を最小にする。"""
    title, cost, total = "仕事の順番", True, "遅れ（重みつき）の合計"

    def __init__(self, df, a):
        super().__init__()
        self.names = labels(df, a.name)
        self.time, self.due = numbers(df, a.time or "所要時間"), numbers(df, a.due or "期限")
        self.weight = numbers(df, a.weight) if a.weight else np.ones(len(df))
        if (self.time <= 0).any() or (self.weight < 0).any():
            ds.fail("所要時間は0より大きく、重みは0以上にしてください。")
        self.time, self.due, self.weight = self.time.tolist(), self.due.tolist(), self.weight.tolist()
        rest = lambda s: self.actions(s)  # noqa: E731
        self.rules["期限の早い順"] = lambda s: min(rest(s), key=lambda j: self.due[j])
        self.rules["短い仕事から"] = lambda s: min(rest(s), key=lambda j: self.time[j] / max(self.weight[j], 1e-9))

    def start(self):
        return (0, 0.0)  # (終えた仕事, 経過時間)

    def actions(self, s):
        return [j for j in range(len(self.names)) if not s[0] >> j & 1]

    def step(self, s, j):
        end = round(s[1] + self.time[j], 6)
        return [(1.0, (s[0] | 1 << j, end), -self.weight[j] * max(0.0, end - self.due[j]))]

    def describe(self, s, j):
        end = s[1] + self.time[j]
        late = max(0.0, end - self.due[j])
        return f"{self.names[j]}: {s[1]:g}〜{end:g}（期限 {self.due[j]:g}" + (f"、{late:g}遅れ）" if late else "）")


class Route(Problem):
    """全ての場所を1回ずつ回って出発点に戻る順番を決め、移動の合計を最小にする。"""
    title, cost, total = "回る順番", True, "移動の合計"

    def __init__(self, df, a):
        super().__init__()
        self.names = labels(df, a.name)
        n = len(df)
        if n < 3:
            ds.fail("3か所以上が必要です。")
        if a.xy:
            pair = a.xy.split(",")
            if len(pair) != 2:
                ds.fail("--xy は、座標の2列を「x,y」の形で指定してください。")
            p = np.column_stack([numbers(df, c.strip()) for c in pair])
            if a.latlon:  # 緯度・経度なら、地球の表面に沿った距離（km）
                lat, lon = np.radians(p).T
                h = np.sin((lat[:, None] - lat) / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
                self.far, self.unit = 2 * 6371 * np.arcsin(np.sqrt(np.clip(h, 0, 1))), "km"
            else:
                self.far = np.hypot(*(p[:, None] - p).transpose(2, 0, 1))
            self.place = p
        else:
            missing = [c for c in self.names if c not in map(str, df.columns)]
            if missing:
                ds.fail("座標の列を --xy で指定するか、場所の名前を列名にした距離の表を渡してください。")
            self.far, self.place = np.column_stack([numbers(df.rename(columns=str), c) for c in self.names]), None
        self.far, self.n = self.far.tolist(), n
        self.rules["いちばん近い場所へ進む"] = lambda s: min(self.actions(s), key=lambda j: self.far[s[1]][j])
        self.rules["表の順に回る"] = lambda s: min(self.actions(s))

    def start(self):
        return (1, 0)  # (回った場所, 今いる場所)。1行目が出発点

    def actions(self, s):
        return [j for j in range(self.n) if not s[0] >> j & 1]

    def step(self, s, j):
        seen = s[0] | 1 << j
        back = self.far[j][0] if seen == (1 << self.n) - 1 else 0.0
        return [(1.0, (seen, j), -(self.far[s[1]][j] + back))]

    def describe(self, s, j):
        return f"{self.names[s[1]]} → {self.names[j]}（{self.far[s[1]][j]:.4g}{self.unit}）"

    def polish(self, plan):
        """回る順番の一部を逆向きにして短くなるなら、直す。直せなくなるまで繰り返す。"""
        order = [0, *(j for _, j in plan)]
        length = lambda o: sum(self.far[a][b] for a, b in zip(o, o[1:] + o[:1]))  # noqa: E731
        best, going = length(order), True
        while going:
            going = False
            for i in range(1, self.n - 1):
                for k in range(i + 1, self.n):
                    trial = order[:i] + order[i:k + 1][::-1] + order[k + 1:]
                    if (value := length(trial)) < best - 1e-9:
                        order, best, going = trial, value, True
        state, plan = self.start(), []
        for j in order[1:]:
            plan.append((state, j))
            state = self.step(state, j)[0][1]
        return -best, plan


class Custom(Problem):
    """利用者が書いた .py を、問題として読み込む。"""
    def __init__(self, path):
        super().__init__()
        path = Path(path)
        if path.suffix != ".py" or not path.is_file():
            ds.fail(f"問題を書いた .py が見つかりません: {path}")
        spec = importlib.util.spec_from_file_location("custom_model", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        missing = [n for n in ("start", "actions", "step") if not callable(getattr(module, n, None))]
        if missing:
            ds.fail(f"{path.name} に、関数 {', '.join(missing)} がありません（見本: examples/custom_model.py）。")
        for name in ("start", "actions", "step", "player", "describe", "title", "cost", "unit", "total", "rules"):
            if hasattr(module, name):
                setattr(self, name, getattr(module, name))
        self.title = self.title or path.stem
        self.game = hasattr(module, "player")


PROBLEMS = {"inventory": Inventory, "allocate": Allocate, "schedule": Schedule, "route": Route}


def arguments(doc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", nargs="?", help="問題の表（csv, xlsx など）")
    p.add_argument("--problem", choices=PROBLEMS, help="inventory=発注計画、allocate=配分、schedule=仕事の順番、route=回る順番")
    p.add_argument("--model", help="自分で書いた問題（.py）。data と --problem の代わりに使う")
    p.add_argument("--out", required=True, help="結果を保存するフォルダ")
    p.add_argument("--name", help="名前の列（省略すると、発注計画は連番、ほかは先頭の列）")
    p.add_argument("--where", help="表の一部だけを使うとき。例: 系列=渋谷店")
    p.add_argument("--sheet", help="Excelのシート名")
    g = p.add_argument_group("発注計画（1行＝1期）")
    g.add_argument("--demand", help="需要の列（既定: 需要）")
    for name, text in (("order-cost", "発注1回の固定費"), ("unit-cost", "1個の仕入れ値"), ("hold-cost", "1個を次の期へ持ち越す費用"),
                       ("short-cost", "1個足りないときの損失"), ("spread", "需要のぶれ（標準偏差）"), ("stock", "最初の在庫")):
        g.add_argument(f"--{name}", type=float, default=0.0, help=text)
    g.add_argument("--capacity", type=float, help="在庫の上限（既定: 最大の需要の4倍）")
    g.add_argument("--lot", type=float, help="発注の単位（既定: 上限の約1/40）")
    g = p.add_argument_group("配分（1行＝1対象、列名＝配る量、値＝成果）")
    g.add_argument("--budget", type=float, help="配る合計")
    g = p.add_argument_group("仕事の順番（1行＝1つの仕事）")
    g.add_argument("--time", help="所要時間の列（既定: 所要時間）")
    g.add_argument("--due", help="期限の列（既定: 期限）")
    g.add_argument("--weight", help="遅れの重みの列")
    g = p.add_argument_group("回る順番（1行＝1か所。1行目が出発点）")
    g.add_argument("--xy", help="座標の2列。例: x,y / 緯度,経度")
    g.add_argument("--latlon", action="store_true", help="座標が「緯度,経度」のとき")
    return p


def load(args) -> Problem:
    if args.model:
        return Custom(args.model)
    if not args.data or not args.problem:
        ds.fail("表と --problem（inventory / allocate / schedule / route）か、--model を指定してください。")
    df, _, _ = ds.load_any(args.data, args.sheet)
    if df is None:
        ds.fail("表のデータを渡してください。")
    if args.where:
        name, _, value = args.where.partition("=")
        if name not in df:
            ds.fail(f"列「{name}」がありません。")
        df = df[df[name].astype(str) == value].reset_index(drop=True)
    if not len(df):
        ds.fail("対象の行がありません。")
    if args.problem == "inventory" and args.order_cost == args.hold_cost == args.short_cost == 0:
        ds.fail("発注計画には、--order-cost、--hold-cost、--short-cost などの費用を指定してください。")
    return PROBLEMS[args.problem](df, args)


def follow(problem, rule, limit=200000) -> float | None:
    """ある決め方を通したときの、報酬の期待値。枝分かれが多すぎれば None。"""
    now, total = {problem.start(): 1.0}, 0.0
    for _ in range(100000):
        after = {}
        for s, p in now.items():
            if not problem.actions(s):
                continue
            for q, t, r in problem.step(s, rule(s)):
                total += p * q * r
                after[t] = after.get(t, 0.0) + p * q
        if not after:
            return total
        if len(after) > limit:
            return None
        now = after
    return None


class TooLarge(Exception):
    pass


def exact(problem, limit: int):
    """後ろから順に、全ての状態の最善の値と行動を求める。{状態: (値, 行動)} と、行動の数を返す。"""
    value, start, moves = {}, problem.start(), 0
    open_states, stack = set(), [(start, None)]
    while stack:  # 次の状態を全て求め終えてから、その状態の値を決める
        s, options = stack.pop()
        if options is None:
            if s in value:
                continue
            if s in open_states:
                ds.fail("同じ状態に何度も戻れる問題です。時点や残り回数を状態に含めて、必ず終わるようにしてください。")
            options = [(a, problem.step(s, a)) for a in problem.actions(s)]
            moves += len(options)
            if len(value) + len(open_states) > limit or moves > 12 * limit:
                raise TooLarge
            if not options:
                value[s] = (0.0, None)
                continue
            open_states.add(s)
            stack.append((s, options))
            stack += [(t, None) for t in {t for _, found in options for _, t, _ in found} if t not in value]
        else:
            pick = max if problem.player(s) == 0 else min
            value[s] = pick(((sum(p * (r + value[t][0]) for p, t, r in found), a) for a, found in options), key=lambda x: x[0])
            open_states.discard(s)
    return value, moves


def compare(problem) -> dict[str, float]:
    if getattr(problem, "game", False):
        return {}
    found = {name: follow(problem, rule) for name, rule in problem.rules.items()}
    return {k: v for k, v in found.items() if v is not None}


def gain_text(problem, value, base: dict) -> str:
    """単純な決め方の中で最も良いものと比べた文。"""
    if not base:
        return ""
    name = max(base, key=base.get)
    gap = value - base[name]
    if gap < -1e-9 * max(1, abs(value)):
        return f"ただし、単純な決め方（{name}、{problem.show(base[name])}）のほうが良い結果でした。この結果は使わず、単純な決め方を選んでください。"
    if gap <= 1e-9 * max(1, abs(value)):
        return f"単純な決め方（{name}）と同じ結果です。"
    ratio = f"{gap / abs(base[name]):.0%}" if abs(base[name]) > 1e-9 else problem.show(gap if not problem.cost else -gap)
    return f"単純な決め方（{name}、{problem.show(base[name])}）より{ratio}{'少なく' if problem.cost else '多く'}なりました。"


def meta(args, problem) -> dict:
    return {"source": Path(args.data or args.model).name, "warnings": [], "classes": None, "task": "decision", "summary": f"問題: {problem.title}"}


def draw_plan(report, problem, plan) -> None:
    """決めた内容を図にする。plan は [(状態, 行動), ...]。"""
    plt = report.plt
    if isinstance(problem, Inventory):
        x = np.arange(len(plan))
        fig, axes = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True)
        axes[0].bar(x, [a for _, a in plan], color=ds.BLUE, width=0.6)
        axes[0].set_title("発注する量", loc="left", fontsize=11)
        axes[1].bar(x, [s[1] for s, _ in plan], color="#a8a8a8", width=0.6, label="期の初めの在庫")
        axes[1].plot(x, problem.demand[:len(plan)], color=ds.ORANGE, marker="o", ms=4, label="需要")
        axes[1].legend(frameon=False, fontsize=9, ncols=2, loc="lower right", bbox_to_anchor=(1, 1))
        shown = np.unique(np.linspace(0, len(x) - 1, min(len(x), 8)).astype(int))
        axes[1].set_xticks(shown, [problem.names[i] for i in shown])
        fig.tight_layout()
        report.figure(fig, "plan.png", "発注と在庫の動き", "棒が立っている期に発注します。需要が見込みどおりだった場合の動きです。")
    elif isinstance(problem, Allocate):
        fig, ax = plt.subplots(figsize=(8, 0.4 * len(plan) + 1))
        ax.barh([problem.names[s[0]] for s, _ in plan][::-1], [a for _, a in plan][::-1], color=ds.BLUE, height=0.6)
        ax.set_xlabel("配る量")
        report.figure(fig, "plan.png", "配り方", f"合計{sum(a for _, a in plan):g}を配ります（上限 {problem.budget:g}）。")
    elif isinstance(problem, Schedule):
        fig, ax = plt.subplots(figsize=(8, 0.36 * len(plan) + 1))
        for i, (s, j) in enumerate(plan):
            late = s[1] + problem.time[j] > problem.due[j] + 1e-9
            ax.barh(i, problem.time[j], left=s[1], color=ds.ORANGE if late else ds.BLUE, height=0.6)
            ax.plot([problem.due[j]] * 2, [i - 0.42, i + 0.42], color=ds.INK, lw=2)
        ax.set_yticks(range(len(plan)), [problem.names[j] for _, j in plan])
        ax.invert_yaxis()
        ax.set_xlabel("時間")
        report.figure(fig, "plan.png", "仕事の予定", "上から順に進めます。黒い縦線が期限、オレンジが期限に遅れる仕事です。")
    elif isinstance(problem, Route) and problem.place is not None:
        order = [0, *(j for _, j in plan), 0]
        p = problem.place[:, ::-1] if problem.unit == "km" else problem.place
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        ax.plot(*p[order].T, color=ds.BLUE, lw=1.8, zorder=1)
        ax.scatter(*p.T, s=36, color=ds.SUB, zorder=2)
        ax.scatter(*p[0], s=120, color=ds.ORANGE, zorder=3)
        for i, name in enumerate(problem.names[:60]):
            ax.annotate(name, p[i], xytext=(5, 5), textcoords="offset points", fontsize=8)
        report.figure(fig, "plan.png", "回る順番", "オレンジが出発点です。")
