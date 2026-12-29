"""数理最適化（線形計画・整数計画）で、制約を守りながら目的を最も良くする組み合わせを求める。

例: python solve.py items.csv --goal max --value 利益 --limit "費用<=100" --limit "人数<=8" --type binary --out results
    python solve.py problem.json --out results

problem.json の形:
  {"goal": "max", "variables": [{"name": "A", "value": 40, "min": 0, "max": 100, "type": "integer"}],
   "constraints": [{"name": "機械の時間", "terms": {"A": 2, "B": 3}, "max": 240}]}
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
import evaluation as ev  # noqa: E402
from decisions import labels, numbers  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TYPES = {"continuous": 0, "integer": 1, "binary": 1}
KIND = {"continuous": "小数でもよい", "integer": "整数", "binary": "選ぶ・選ばない"}


def limit_of(text: str):
    found = re.fullmatch(r"\s*(.+?)\s*(<=|>=|=)\s*(-?[\d.,]+)\s*", text)
    if not found:
        ds.fail(f"制約「{text}」を読めません。「費用<=100」のように書いてください。")
    try:
        value = float(found[3].replace(",", ""))
    except ValueError:
        ds.fail(f"制約「{text}」の数値を読めません。")
    return found[1], (-np.inf if found[2] == "<=" else value), (np.inf if found[2] == ">=" else value)


def from_table(args) -> dict:
    df, _, _ = ds.load_any(args.data, args.sheet)
    if df is None:
        ds.fail("表のデータか、problem.json を渡してください。")
    if not args.value or not args.limit and not args.count and not args.group:
        ds.fail("--value（良くしたい列）と、--limit（制約）を指定してください。")
    names, n = labels(df, args.name), len(df)
    low = numbers(df, args.lower) if args.lower else np.zeros(n)
    high = numbers(df, args.upper) if args.upper else np.full(n, 1.0 if args.type == "binary" else np.inf)
    rows = [(name, numbers(df, name), a, b) for name, a, b in map(limit_of, args.limit)]
    if args.count:
        _, a, b = limit_of("件数" + args.count)
        rows.append(("選ぶ数" if args.type == "binary" else "合計の量", np.ones(n), a, b))
    for text in args.group:
        column, a, b = limit_of(text)
        if column not in df:
            ds.fail(f"列「{column}」がありません。")
        rows += [(f"{column}={k}", (df[column].astype(str) == k).to_numpy(float), a, b) for k in dict.fromkeys(df[column].astype(str))]
    return {"goal": args.goal, "names": names, "value": numbers(df, args.value), "low": low, "high": high, "type": [args.type] * n,
            "rows": [r[0] for r in rows], "A": np.array([r[1] for r in rows]).reshape(len(rows), n),
            "least": np.array([r[2] for r in rows]), "most": np.array([r[3] for r in rows])}


def from_json(path: Path) -> dict:
    try:
        spec = json.loads(path.read_text(encoding="utf-8-sig"))
        variables, goal = spec["variables"], spec["goal"]
        names = [str(v["name"]) for v in variables]
        kind = [v.get("type", "continuous") for v in variables]
        low = np.array([float(v.get("min", 0)) for v in variables])
        high = np.array([float(v.get("max", 1 if k == "binary" else np.inf)) for v, k in zip(variables, kind)])
        value = np.array([float(v.get("value", 0)) for v in variables])
        rules = spec.get("constraints", [])
        A = np.zeros((len(rules), len(names)))
        place = {name: j for j, name in enumerate(names)}
        for i, rule in enumerate(rules):
            for name, w in rule["terms"].items():
                if name not in place:
                    ds.fail(f"制約「{rule.get('name', i + 1)}」にある「{name}」が、variables にありません。")
                A[i, place[name]] = float(w)
        least = np.array([float(r.get("min", -np.inf)) for r in rules])
        most = np.array([float(r.get("max", np.inf)) for r in rules])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError) as error:
        ds.fail(f"{path.name} の形が正しくありません（{type(error).__name__}: {error}）。--help の見本に合わせてください。")
    if goal not in ("max", "min") or not names or set(kind) - set(TYPES) or len(set(names)) < len(names):
        ds.fail("goal は max か min、type は continuous / integer / binary、変数名は重複なしにしてください。")
    return {"goal": goal, "names": names, "value": value, "low": low, "high": high, "type": kind,
            "rows": [str(r.get("name", f"制約{i + 1}")) for i, r in enumerate(rules)], "A": A, "least": least, "most": most}


def solve(q, seconds, least=None, most=None):
    from scipy.optimize import Bounds, LinearConstraint, milp

    rows = LinearConstraint(q["A"], q["least"] if least is None else least, q["most"] if most is None else most) if len(q["rows"]) else ()
    return milp(q["value"] * (-1 if q["goal"] == "max" else 1), integrality=np.array([TYPES[k] for k in q["type"]]),
                bounds=Bounds(q["low"], q["high"]), constraints=rows, options={"time_limit": seconds})


def conflict(q, seconds) -> list[str]:
    """守れない制約があるとき、どれをどれだけゆるめれば解けるかを調べる。"""
    m, n = q["A"].shape
    size = np.maximum(np.abs(np.where(np.isfinite(q["most"]), q["most"], q["least"])), 1.0)
    wide = {**q, "goal": "min", "value": np.r_[np.zeros(n), 1 / size, 1 / size], "low": np.r_[q["low"], np.zeros(2 * m)],
            "high": np.r_[q["high"], np.full(2 * m, np.inf)], "type": q["type"] + ["continuous"] * (2 * m),
            "A": np.hstack([q["A"], np.eye(m), -np.eye(m)])}
    found = solve(wide, seconds)
    if found.x is None:
        return []
    short, over = found.x[n:n + m], found.x[n + m:]
    return [f"「{name}」の下限を{ds.short(a)}下げる" for name, a in zip(q["rows"], short) if a > 1e-6] + [
        f"「{name}」の上限を{ds.short(b)}上げる" for name, b in zip(q["rows"], over) if b > 1e-6]


def greedy(q):
    """比べる相手: 制約の使用量あたりの効果が大きいものから、入るだけ入れる。"""
    if q["goal"] != "max" or np.isfinite(q["least"]).any() or (q["A"] < 0).any() or (q["low"] != 0).any() or not len(q["rows"]):
        return None
    left, x = q["most"].copy(), np.zeros(len(q["names"]))
    use = (q["A"] / np.maximum(q["most"], 1e-12)[:, None]).sum(axis=0)
    for j in np.argsort(-q["value"] / np.maximum(use, 1e-12), kind="stable"):
        need = q["A"][:, j] > 0
        room = min([q["high"][j], *(left[need] / q["A"][need, j])])
        if q["value"][j] <= 0 or not np.isfinite(room):
            continue
        x[j] = np.floor(room + 1e-9) if TYPES[q["type"][j]] else room
        left -= q["A"][:, j] * x[j]
    return float(q["value"] @ x)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", help="1行＝1つの選択肢の表、または problem.json")
    p.add_argument("--out", required=True, help="結果を保存するフォルダ")
    p.add_argument("--name", help="選択肢の名前の列（既定: 先頭の列）")
    p.add_argument("--goal", choices=["max", "min"], default="max", help="合計を最大にするか最小にするか")
    p.add_argument("--value", help="良くしたい値の列（1単位あたり）")
    p.add_argument("--limit", action="append", default=[], help='合計の制約。例: "費用<=100"。何度でも指定できる')
    p.add_argument("--count", help='選ぶ数の制約。例: "<=5"')
    p.add_argument("--group", action="append", default=[], help='区分ごとの数の制約。例: "分類<=2"')
    p.add_argument("--type", choices=TYPES, default="binary", help="binary=選ぶか選ばないか、integer=個数、continuous=小数でもよい量")
    p.add_argument("--lower", help="1つごとの下限の列")
    p.add_argument("--upper", help="1つごとの上限の列")
    p.add_argument("--seconds", type=float, default=60, help="計算時間の上限（秒）")
    p.add_argument("--sheet", help="Excelのシート名")
    args = p.parse_args()
    path, out = Path(args.data), Path(args.out)
    if path.suffix == ".json" and not path.is_file():
        ds.fail(f"ファイルが見つかりません: {path}")
    q = from_json(path) if path.suffix == ".json" and not args.value else from_table(args)
    if (q["low"] > q["high"]).any():
        ds.fail(f"下限が上限を超えています: {q['names'][int((q['low'] > q['high']).argmax())]}")

    found = solve(q, args.seconds)
    if found.status == 2 or (found.x is None and found.status == 4):
        fixes = conflict(q, args.seconds)
        ds.fail("全ての制約を同時に守る組み合わせはありません。" + (f"\n例えば、次のようにゆるめると解けます: {'、'.join(fixes[:6])}" if fixes else ""))
    if found.status == 3:
        ds.fail("目的の値をいくらでも良くできてしまいます。上限の制約が抜けていないか確認してください。")
    if found.x is None:
        ds.fail(f"{args.seconds:g}秒では、条件を満たす組み合わせが見つかりませんでした。--seconds を増やしてください。")
    x = np.where([TYPES[k] for k in q["type"]], np.round(found.x), found.x)
    x[np.abs(x) < 1e-9] = 0
    used = q["A"] @ x
    slack = 1e-6 * np.maximum(1, np.abs(q["A"]) @ np.abs(x))
    if ((used > q["most"] + slack) | (used < q["least"] - slack)).any():  # 求めた答えを、自分で確かめる
        ds.fail("計算の誤差が大きく、制約を守れていません。数値の桁をそろえて（円を万円にするなど）やり直してください。")
    total, proven, notes = float(q["value"] @ x), found.status == 0, []
    word, sign = ("最大" if q["goal"] == "max" else "最小"), 1 if q["goal"] == "max" else -1
    verdict = f"制約を全て守ったうえで、目的の合計は{ds.short(total)}が{word}です。" if proven else (
        f"目的の合計が{ds.short(total)}の組み合わせが見つかりましたが、時間内に{word}とは確かめられませんでした（残る改善の余地は最大{found.mip_gap:.1%}）。")
    simple = greedy(q)
    if simple is not None and simple > 0:
        gain = total / simple - 1
        verdict += f"効率の良い順に選ぶ単純な方法（{ds.short(simple)}）より{gain:.1%}多くなりました。" if gain > 5e-4 else "効率の良い順に選ぶ単純な方法と、同じ結果です。"

    # 制約を1割動かすと、目的がどう変わるか
    rows = []
    for i, name in enumerate(q["rows"]):
        for side, text in (("most", "上限"), ("least", "下限")):
            edge = q[side][i]
            if not np.isfinite(edge):
                continue
            tight, effect = abs(used[i] - edge) <= max(slack[i], 1e-6 * abs(edge)), {}
            if len(q["rows"]) <= 40 and edge != 0:
                for ratio in (-0.1, 0.1):
                    moved = {k: q[k].copy() for k in ("least", "most")}
                    moved[side][i] = edge + ratio * abs(edge)
                    if (moved["least"] > moved["most"]).any():
                        continue
                    again = solve(q, min(10, args.seconds), **moved)
                    effect[ratio] = float(q["value"] @ again.x) - total if again.x is not None and again.status == 0 else None
            rows.append({"制約": name, "種類": text, "限度": edge, "使った量": used[i], "余り": abs(edge - used[i]), "限度いっぱい": tight, "effect": effect})
    changing = [r for r in rows if r["effect"].get(0.1) or r["effect"].get(-0.1)]
    if not any(r["限度いっぱい"] for r in rows) and rows:
        notes.append("どの制約も限度いっぱいではありません。整数や1つごとの上限で決まっているか、制約がゆるすぎる可能性があります。")
    notes.append("最も良いのは、渡した数字と制約のもとでの話です。入れ忘れた条件や、見積もりの誤差がないか確かめてください。")

    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({"名前": q["names"], "量": x, "1単位の値": q["value"], "目的への寄与": q["value"] * x})
    table.to_csv(out / "solution.csv", index=False, encoding="utf-8-sig")
    (out / "metrics.json").write_text(json.dumps(
        {"verdict": verdict, "objective": total, "proven": proven, "greedy": simple, "solution": {n: float(v) for n, v in zip(q["names"], x) if v},
         "constraints": [{k: (v if k != "effect" else {str(a): b for a, b in v.items()}) for k, v in r.items() if k != "限度いっぱい"} | {"限度いっぱい": bool(r["限度いっぱい"])} for r in rows],
         "notes": notes}, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    chosen = table[table["量"] != 0]
    print("判定:", verdict)
    print(f"採用: {len(q['names'])}個のうち{len(chosen)}個")
    for _, r in chosen.reindex((chosen["目的への寄与"].abs()).sort_values(ascending=False, kind="stable").index).head(20).iterrows():
        print(f"  {r['名前']}: {r['量']:.6g}（寄与 {ds.short(r['目的への寄与'])}）")
    if len(chosen) > 20:
        print(f"  ほか{len(chosen) - 20}個は solution.csv を参照")
    print("制約:")

    def move(r, ratio):
        change = r["effect"].get(ratio, 0)
        return "解なし" if change is None else "変化なし" if abs(change) < 1e-6 * max(1, abs(total)) else f"{'+' if change > 0 else ''}{ds.short(change)}"
    for r in sorted(rows, key=lambda r: not r["限度いっぱい"])[:12]:
        text = f"、{r['種類']}を1割増やすと目的は{move(r, 0.1)}" if r["effect"] else ""
        print(f"  {r['制約']}: {ds.short(r['使った量'])} / {r['種類']} {ds.short(r['限度'])}（{'限度いっぱい' if r['限度いっぱい'] else '余り ' + ds.short(r['余り'])}{text}）")
    for note in notes:
        print("注意:", note)

    report = ev.Report(out, "数理最適化 解析結果", {"source": path.name, "warnings": [], "classes": None, "task": "decision",
                                              "summary": f"変数{len(q['names'])}個、制約{len(q['rows'])}個"})
    report.heading("選ばれた組み合わせ")
    report.table(["名前", "量", "1単位の値", "目的への寄与"], [[r["名前"], f"{r['量']:.6g}", ds.short(r["1単位の値"]), ds.short(r["目的への寄与"])] for _, r in chosen.head(200).iterrows()])
    bars = [r for r in rows if r["種類"] == "上限" and r["限度"] > 0][:25]
    if bars:
        fig, ax = report.plt.subplots(figsize=(8, 0.4 * len(bars) + 1))
        share = [r["使った量"] / r["限度"] for r in bars][::-1]
        ax.barh([r["制約"] for r in bars][::-1], share, color=[ds.ORANGE if r["限度いっぱい"] else ds.BLUE for r in bars][::-1], height=0.6)
        ax.axvline(1, color=ds.INK, lw=1, ls="--")
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        report.figure(fig, "limits.png", "制約をどれだけ使ったか", "破線が上限です。オレンジの制約は使い切っていて、結果を左右しています。")
    if rows:
        report.heading("制約を動かすと、どう変わるか", "限度を1割動かして解き直したときの、目的の合計の変化です。大きく変わる制約ほど、見直す価値があります。")
        report.table(["制約", "種類", "限度", "使った量", "1割減らす", "1割増やす"],
                     [[r["制約"], r["種類"], ds.short(r["限度"]), ds.short(r["使った量"]), move(r, -0.1) if r["effect"] else "-", move(r, 0.1) if r["effect"] else "-"] for r in rows[:60]])
    report.write(verdict, notes, {"目的": f"合計を{word}にする", "変数の種類": "、".join(KIND[k] for k in dict.fromkeys(q["type"])), "最善と確認": "済み" if proven else "時間切れ"})


if __name__ == "__main__":
    main()
