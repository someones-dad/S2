"""対話で聞き取った内容から、次に聞くこと、または薦める手法を短く表示する。

使い方:
    python recommend.py                                    # 最初に聞くこと
    python recommend.py goal=predict want=rules rows=300
    python recommend.py goal=predict want=accuracy --data customers.csv --target 解約

分からない答えは「項目=unsure」とする。--data を付けると、件数や、連続値とカテゴリの内訳などはファイルから調べる。
数値か区分か疑わしい列は「確認」に出る。確かめた答えは --categorical / --numeric / --drop で渡す。
手法ごとの向き不向き（点数と理由）は、各 method.json の fit に書いてある。
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import warnings
from pathlib import Path

REFERENCES = Path(__file__).resolve().parent.parent / "references"
UNSURE = "unsure"

# 予測の前に調べておくとよいこと
FIRST = {"forecast": "autocorrelation（周期と、効いている過去）、adf-test（差を取るか）、stl（傾向と季節）、changefinder（途中の変化）",
         "predict": "kl-divergence（結果によって分布が違う項目）、kernel-density（偏りや山の数）。運用を始めたら kl-divergence で入力の変化を見張る"}
# 結果が出たあとに使えること
NEXT = {"predict": "auc（モデルの差が偶然か）、roc-curve（何%以上を対象にするか）、shap（予測の理由）"}

GOALS = {
    "predict": "結果を予測・分類する、または何が効いているかを知る（解約、価格、合否など）",
    "forecast": "値の履歴から、この先の値を予測する（来月の売上など）",
    "group": "似たものどうしに分ける（顧客のタイプ分けなど）",
    "anomaly": "おかしなデータを探す（不正、故障、入力ミスなど）",
    "summarize": "多くの項目を、少なくまとめる・減らす",
    "understand": "データの性質を調べる・確かめる（平均、ばらつき、分布の形、周期、2つのデータの違いなど）",
    "evaluate": "作った予測モデルを確かめる（良し悪し、線を引く位置、予測の理由）",
    "optimize": "制約の中で、最も良い決め方を求める（予算、発注、順番など）",
    "text": "文字列を、別の書き方に変換する（表記の統一など）",
    "other": "どれにも当てはまらない（集計、画像や文章の生成、施策の効果の証明など）",
}

TYPES = {"number": "連続値（金額、回数、温度など）が中心", "mixed": "連続値とカテゴリが混ざっている",
         "category": "カテゴリ（地域、プラン、性別など）が中心"}

# (項目, 聞く条件, 質問, {答え: 説明})。上から順に、まだ分からないものを1つずつ聞く。
QUESTIONS = [
    ("goal", {}, "結果を見て、何を決めたい・知りたいですか", GOALS),
    ("labels", {"goal": ["predict"]}, "予測したい結果が、過去の分は記録されていますか（例: 解約した・しない）",
     {"yes": "記録がある", "no": "記録がない"}),
    ("find", {"goal": ["anomaly"]}, "探したいのは、どちらですか",
     {"row": "ほかと違う、1件ごとのデータ（不正な取引、入力ミスなど）", "change": "時間の流れの中で、様子が変わった時点（設備の不調の始まりなど）"}),
    ("labels", {"goal": ["anomaly"], "find": ["row", UNSURE]}, "過去に「異常だった」と分かっている記録が、数十件以上ありますか",
     {"yes": "ある", "no": "ない、または数件だけ"}),
    ("look", {"goal": ["understand"]}, "何を調べたいですか",
     {"average": "平均（ふつうの値の大きさ）", "spread": "ばらつきの大きさ", "tail": "極端な値の出やすさ",
      "shape": "値の分布の形や、確率", "differ": "2つのデータの違い（先月と今月、解約した人としない人など）", "time": "時間とともに動く値の性質"}),
    ("whole", {"look": ["average", "spread"]}, "手元のデータは、知りたい対象の全てですか",
     {"yes": "全て（全社員、全店舗など）", "no": "一部（アンケートの回答、抜き取り検査など）"}),
    ("form", {"look": ["shape"]}, "分布について、何をしたいですか",
     {"free": "形を見たい（山がいくつあるかなど）", "formula": "式で表して、確率の計算や見積もりに使いたい",
      "compare": "どの表し方がよいか比べて、確率を求めたい", "hypothesis": "「5%か、8%か」のように、候補の値を比べたい"}),
    ("differ", {"look": ["differ"]}, "2つのデータの違いの、何を知りたいですか",
     {"size": "どの項目が、どれだけ違うか", "rows": "どの行が違うか、または偏りを重みで直したい"}),
    ("time", {"look": ["time"]}, "時間とともに動く値の、何を知りたいですか",
     {"cycle": "周期があるか、何日前の値が関係するか", "stable": "水準が落ち着いているか（予測の前の確認）",
      "split": "季節の影響を除いた、本当の増減", "change": "いつ様子が変わったか"}),
    ("check", {"goal": ["evaluate"]}, "予測について、何を確かめたいですか",
     {"power": "どれだけ見分けられているか、どのモデルが良いか（はい・いいえなどの分類）", "cut": "確率が何%以上なら対象にするか",
      "reason": "なぜその予測になったか、何を手がかりにしているか", "error": "数値の予測が、どれだけ外れるか"}),
    ("want", {"goal": ["predict"], "labels": ["yes", UNSURE]}, "結果として、何がいちばん欲しいですか",
     {"accuracy": "できるだけ当たる予測", "easy": "手間をかけず、安定した予測",
      "formula": "どの項目がどれだけ効くかを、数字で説明したい", "rules": "人が読んで使える判断のルール",
      "select": "必要な項目だけに絞りたい"}),
    ("others", {"goal": ["forecast"]}, "価格や天気など、ほかの項目の影響も予測に使いたいですか",
     {"yes": "使いたい", "no": "値の履歴だけでよい"}),
    ("period", {"goal": ["forecast"], "others": ["no", UNSURE]}, "曜日や季節のように、決まった間隔の繰り返しがありますか",
     {"yes": "ある", "no": "ない"}),
    ("style", {"goal": ["forecast"], "others": ["no", UNSURE], "period": ["yes", UNSURE]}, "予測の説明は、どちらが必要ですか",
     {"simple": "「水準・傾向・周期」に分けた、分かりやすい説明", "formula": "統計の式や検定に基づく説明"}),
    ("cover", {"goal": ["group"]}, "どのグループにも合わないものは、どう扱いますか",
     {"all": "全員を、必ずどこかに入れる", "outliers": "「どこにも属さない」として分けてよい"}),
    ("number", {"goal": ["group"]}, "グループの数の希望はありますか",
     {"known": "ある（またはだいたい決まっている）", "unknown": "見当がつかない"}),
    ("aim", {"goal": ["summarize"]}, "まとめる目的は何ですか",
     {"view": "全体像を図で見る、項目を少数の指標にまとめる", "select": "ある結果の予測に要る項目だけを、元のまま残す"}),
    ("decide", {"goal": ["optimize"]}, "決めたいことは、どれに近いですか",
     {"pick": "何をどれだけ選ぶか（施策の選択、生産量、割り当て、シフト）",
      "stages": "時期や段階を追って決める、または運が絡む（発注計画、段階的な配分）",
      "route": "順番や経路（訪問順、作業順）", "game": "ゲームの手など、試しながら探すもの"}),
    ("count", {"goal": ["optimize"], "decide": ["route"]}, "並べるものは、いくつありますか",
     {"few": "18個まで", "many": "19個以上"}),
    ("kind", {"goal": ["text"]}, "どのような変換ですか",
     {"fixed": "書き方をそろえるなど、規則のある変換", "free": "自由な文章の翻訳、要約、対話"}),
    ("pairs", {"goal": ["text"], "kind": ["fixed", UNSURE]}, "変換前と、正しい変換後の組は、何組ありますか",
     {"many": "数千組ある", "some": "数百組", "few": "200組未満、または無い"}),
    ("types", {"goal": ["predict", "group", "summarize"]}, "使う項目は、連続値とカテゴリのどちらが多いですか", TYPES),
    ("rows", {"goal": ["predict", "forecast", "group", "anomaly", "summarize"]},
     "データは何件（何行）ありますか。数で答えてもらうか、ファイルをもらえば調べられます",
     {"small": "500件未満", "normal": "500件〜数十万件", "large": "数十万件以上"}),
]
# 質問はしないが、データや会話から分かれば使う項目
FACTS = {"similar": {"yes": "似た動きの項目がある", "no": "似た動きの項目はない"},
         "wide": {"yes": "項目が十数個を超える", "no": "項目は十数個まで"},
         "levels": {"many": "種類が50を超えるカテゴリがある", "few": "カテゴリの種類は多くない"},
         "types": TYPES}
# 表示に値する場面。ここにない goal や答えなら、推薦に関係しないので省く
WORTH_SHOWING = {"similar": ("yes", ["predict"]), "wide": ("yes", ["group"]),
                 "levels": ("many", ["predict", "group", "anomaly", "summarize"])}

# 薦める手法がないときに伝えること。先に当てはまったものを使う
ADVICE = [
    ({"goal": ["other"]}, "このスキルに合う手法はありません。件数や合計を出すだけなら、普通の表計算で足ります。画像・文章の生成には学習済みの大きなモデル、"
     "施策の効果の証明には比較実験が必要です。無理に当てはめず、その旨を伝えてください。"),
    ({"goal": [UNSURE]}, "目的がまだ決まっていません。「結果を見て、だれが、何を決めるのか」「いま困っていること」を聞いてください。"
     "データがあれば、列の内容から、できることの例を2〜3個示して選んでもらいます。"),
    ({"goal": ["predict"], "labels": ["no"]}, "結果の記録がないと、予測は学習できません。まず記録を集めることを勧めます。"
     "今のデータでできるのは、タイプ分け（goal=group）か、変わったデータ探し（goal=anomaly）です。"),
    ({"goal": ["text"], "kind": ["free"]}, "自由な文章の翻訳・要約・対話は、このスキルの対象外です。学習済みの大きなモデル（対話AIなど）が必要です。"),
    ({"goal": ["text"], "pairs": ["few"]}, "例が少なすぎて学習できません。規則を書き出し、置き換えのプログラムにするほうが確実です。"),
    ({"goal": ["understand"], "look": [UNSURE]}, "調べたいことを、もう少し具体的に聞いてください。「その数字を見て何を決めるのか」「比べたい相手はあるか」"
     "「日付の順に並ぶデータか」の3つです。データがあれば、先に profile_data.py で列を見て、例を示して選んでもらいます。"),
    ({"goal": ["evaluate"], "check": ["error"]}, "追加の手法は要りません。学習したときの出力とレポートに、RMSE・MAE・決定係数と、単純な予測との比較が出ています。それを読んで伝えてください。"),
    ({"goal": ["optimize"], "decide": [UNSURE]}, "決めたいことを、もう少し具体的に聞いてください。「何を決めるのか」「良し悪しを測る数字は何か」「守る制約は何か」の3つです。"),
]
# 始める前に確かめること
CHECKS = {
    "predict": "予測する時点で、まだ分からない項目が混ざっていないか",
    "forecast": "何時点先まで要るか。値上げや催事など、これまでと違う予定があるか",
    "group": "分けたあと、グループごとに何を変えるのか。分け方に使いたくない項目（IDや結果の列）はどれか",
    "anomaly": "見つかった候補を、だれがどう確かめるのか",
    "summarize": "数値の項目が中心か（文字の項目が中心だと向かない）",
    "understand": "データの集め方に偏りがないか（答えた人だけ、特定の時期だけなど）。どの列を、どの単位で見るか",
    "evaluate": "学習に使っていないデータの予測か。予測の理由を調べるには、このスキルで学習したモデルが要る（なければ goal=predict から）",
    "optimize": "目的（増やす・減らす数字）と制約の数字がそろっているか。なければ、推測せずに聞く",
    "text": "規則をはっきり書ける変換なら、置き換えのプログラムのほうが確実。ほかの書き方が混ざる予定はあるか",
}
# 連続値とカテゴリの混ざり方に応じた助言
TYPE_ADVICE = [
    ({"goal": ["predict"], "types": ["mixed", "category"]}, "カテゴリは変換時に自動で直すので、そのまま渡してよい。"
     "「小・中・大」のように順序があるものは、1・2・3に直すと順序も生かせる（順序のないものは直さない）"),
    ({"goal": ["group"], "types": ["mixed"]}, "カテゴリの列の影響で分かれ方が偏ることがある。カテゴリを --drop して連続値だけで分けた結果とも比べ、意味の通るほうを選ぶ"),
    ({"goal": ["group"], "types": ["category"]}, "カテゴリが中心のデータに最適なグループ分けの手法は、このスキルにない。"
     "まずカテゴリの組み合わせごとの件数を集計し、足りなければ参考として使う、と伝える"),
    ({"goal": ["anomaly"], "types": ["mixed", "category"]}, "まれなカテゴリというだけで異常とされることがある。見つかった候補は、理由を見て確かめる"),
    ({"goal": ["summarize"], "types": ["mixed", "category"]}, "カテゴリは要約に向かない。連続値の列だけで要約し、カテゴリは図の色分けなどに使うとよい"),
]


def matches(when: dict, answers: dict) -> bool:
    return all(answers.get(key) in values for key, values in when.items())


def next_question(answers: dict):
    return next((q for q in QUESTIONS if q[0] not in answers and matches(q[1], answers)), None)


def load_specs() -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(REFERENCES.glob("*/method.json"))]


def advice(answers: dict) -> str:
    return next((text for when, text in ADVICE if matches(when, answers)), "")


def rank(specs: list[dict], answers: dict, rows: int | None = None) -> tuple[list, list]:
    """(点数, 手法, 良い理由, 注意) の高い順の一覧と、(手法, 除いた理由) の一覧を返す。"""
    chosen, dropped = [], []
    for spec in specs:
        fit = spec.get("fit", {})
        if f"goal={answers.get('goal')}" not in fit:
            continue
        score, good, bad, reject = 0, [], [], ""
        for key, text in fit.items():
            conditions = [part.split("=") for part in key.split("&")]
            if not all(answers.get(name) == value for name, value in conditions):
                continue
            mark, _, reason = text.partition(" ")
            if mark == "x":
                reject = reject or reason
            else:
                score += int(mark)
                if reason:
                    (good if int(mark) > 0 else bad).append((abs(int(mark)), reason))
        if rows is not None and rows < spec.get("min_rows", 0):
            reject = f"{rows}件では少なすぎる（最低の目安 {spec['min_rows']}件）"
        elif rows is not None and rows < spec.get("recommended_rows", 0):
            bad.append((0, f"{rows}件は少なめ（推奨 {spec['recommended_rows']}件以上）。結果がばらつきやすい"))
        if answers.get("levels") == "many" and (spec.get("input") or {}).get("categorical") == "onehot":
            bad.append((0, "種類の多いカテゴリは、多い順に50種類しか使わない"))
        if reject:
            dropped.append((spec, reject))
        else:
            order = lambda items: [reason for _, reason in sorted(items, key=lambda item: -item[0])]
            chosen.append((score, spec, order(good), order(bad)))
    return sorted(chosen, key=lambda item: -item[0]), dropped


def goals_of(name: str, when: dict) -> list[str]:
    """その質問をする goal。条件に goal がないのは、最初の質問と、understand の細かい質問。"""
    return when.get("goal") or (list(GOALS) if name == "goal" else ["understand"])


def options_of(key: str, answers: dict) -> dict:
    """その項目で使える答え。goal によって選択肢が変わる項目（labels）にも対応する。"""
    found = {}
    for name, when, _, options in QUESTIONS:
        if name == key and (not answers.get("goal") or answers["goal"] in goals_of(name, when)):
            found.update(options)
    return found or FACTS.get(key, {})


def read_answers(items: list[str]) -> tuple[dict, int | None]:
    answers, rows = {}, None
    for item in sorted(items, key=lambda text: not text.startswith("goal=")):
        key, separator, value = item.partition("=")
        options = options_of(key, answers)
        if key == "rows" and re.fullmatch(r"[\d,]+", value):
            rows = int(value.replace(",", ""))
            value = size_of(rows)
        if not separator or not options:
            names = dict.fromkeys([q[0] for q in QUESTIONS if not answers.get("goal") or answers["goal"] in goals_of(q[0], q[1])])
            raise SystemExit(f"エラー: '{item}' は使えません。項目=答え の形で、項目は {', '.join(dict.fromkeys([*names, *FACTS]))} から選んでください。")
        if value != UNSURE and value not in options:
            raise SystemExit(f"エラー: {key} の答えは {', '.join([*options, UNSURE])} から選んでください。")
        answers[key] = value
    return answers, rows


def size_of(rows: int) -> str:
    return "small" if rows < 500 else "normal" if rows < 300_000 else "large"


def has_period(values, dates) -> bool | None:
    """時点ごとの合計に、曜日や月の周期があるか。判断できないときは None。"""
    import numpy as np
    import pandas as pd

    when = pd.to_datetime(dates.astype(str).str.replace(r"[年月]", "-", regex=True).str.rstrip("日-"), errors="coerce", format="mixed")
    series = values.groupby(when).mean().sort_index()
    if len(series) < 10:
        return None
    gap = pd.Series(series.index).diff().median()
    days = gap.total_seconds() / 86400
    season = 24 if days < .05 else 7 if .9 < days < 1.1 else 52 if 6 < days < 8 else 12 if 27 < days < 32 else 4 if 88 < days < 93 else None
    if season is None or len(series) < season * 2.5:
        return None
    step = np.diff(series.interpolate().to_numpy(float))
    step = step - step.mean()
    power = float(step @ step)
    if power == 0:
        return False
    return float(step[season:] @ step[:-season]) / power > max(.3, 2 / len(step) ** .5)


def short(names) -> str:
    return "、".join(f"「{name}」" for name in names[:5]) + (f" など{len(names)}列" if len(names) > 5 else "")


def column_facts(others, given: argparse.Namespace) -> tuple[dict, list[str]]:
    """連続値とカテゴリの内訳を調べ、疑わしい列の確認と、変換時に付ける指定を返す。"""
    import columns

    categorical, drop = list(given.categorical), list(given.drop)
    others = others.drop(columns=drop, errors="ignore")
    found = columns.survey(others, categorical, given.numeric)
    codes, ids, dirty = (found["doubts"][key] for key in ("code", "id", "dirty"))
    notes = []
    if given.auto and (codes or ids):  # 任されたときは、聞かずに前提を置く
        if codes:
            notes.append(f"前提として伝える: {short(codes)}は、数字でも区分とみなしました。")
        if ids:
            notes.append(f"前提として伝える: {short(ids)}は、識別番号とみなして使いません。")
        categorical, drop = [*categorical, *codes], [*drop, *ids]
        found = columns.survey(others.drop(columns=ids), categorical, given.numeric)
    elif codes or ids:
        if codes:
            notes.append(f"{short(codes)}は、区分や番号ですか、それとも大小に意味がある量ですか。"
                         "区分なら --categorical 列名、量なら --numeric 列名 を付けて再実行する（複数はカンマ区切り）。")
        if ids:
            notes.append(f"{short(ids)}は、識別するためだけの番号ですか。"
                         "そうなら --drop 列名、量なら --numeric 列名 を付けて再実行する。")
    if dirty:
        notes.append(f"{short(dirty)}は、ほとんどが数値なのに文字が混ざり、カテゴリか文章とみなされます。"
                     "量なら、「不明」などの文字を空欄に直したファイルを作って使う。カテゴリなら --categorical 列名 を付ける。")
    facts = {"levels": "many" if found["many"] else "few"}
    if kind := columns.balance(found):
        facts["types"] = kind
        many = "、".join(f"{name} {count}種類" for name, count in found["many"][:3])
        notes.insert(0, f"内訳は連続値{len(found['amounts'])}列、カテゴリ{len(found['categories']) + len(found['flags'])}列"
                     + (f"（種類が多い: {many}）" if many else "") + "。")
    options = [f"{flag} {','.join(names)}" for flag, names in (("--categorical", categorical), ("--drop", drop)) if names]
    if options:
        notes.append("変換時に付ける指定: " + " ".join(options))
    return facts, notes


def facts_from(given: argparse.Namespace, answers: dict) -> tuple[dict, int, list[str]]:
    """ファイルから、聞かなくても分かることを調べる。"""
    path, target, sheet = given.data, given.target, given.sheet
    import ds_common as ds
    import pandas as pd
    from profile_data import looks_like_time

    df, array, y = ds.load_any(path, sheet)
    rows, notes, goal = len(df if df is not None else array), [], answers.get("goal")
    facts = {"rows": size_of(rows)}
    if goal == "text":
        facts = {"pairs": "many" if rows >= 1000 else "some" if rows >= 200 else "few"}
    if df is None:
        if y is not None and goal == "predict":
            facts["labels"] = "yes"
        facts["wide"] = "yes" if array.ndim > 1 and array[0].size > 12 else "no"
        if goal in ("predict", "group", "anomaly", "summarize"):
            facts["types"] = "number"
        if goal == "anomaly" and array.ndim > 1:
            facts["find"] = "row"
        return facts, rows, notes
    if target and target not in df:
        ds.fail(f"列 '{target}' がありません。列: {', '.join(map(str, df.columns))}")
    for name in [*given.categorical, *given.numeric, *given.drop]:
        if name not in df:
            ds.fail(f"列 '{name}' がありません。列: {', '.join(map(str, df.columns))}")
    others = df.drop(columns=[target] if target else [])
    if goal in ("predict", "group", "anomaly", "summarize"):
        more, notes = column_facts(others, given)
        facts.update(more)
    facts["wide"] = "yes" if others.shape[1] > 12 else "no"
    numbers = others.select_dtypes("number")
    if target and goal == "predict" and df[target].notna().any():
        facts["labels"] = "yes"
    if numbers.shape[1] > 1:
        close = (numbers.sample(min(rows, 5000), random_state=0).corr().abs() > .85).to_numpy().sum() > numbers.shape[1]
        facts["similar"] = "yes" if close or others.shape[1] > rows / 5 else "no"
    if goal in ("predict", "forecast") and not target:
        notes.append(f"予測したい列はどれかを聞き、--target で渡してください。列: {', '.join(map(str, df.columns[:20]))}{' など' if df.shape[1] > 20 else ''}")
    times = [name for name in others if looks_like_time(others[name])]
    numeric_target = target and pd.api.types.is_numeric_dtype(df[target])
    if goal == "anomaly" and not times:
        facts["find"] = "row"
    if goal == "forecast":
        if not times:
            notes.append("日時の列が見つかりません。いつの値かを表す列があるかを聞いてください。")
        elif target and not numeric_target:
            notes.append(f"「{target}」は数値ではないため、この先の値の予測には使えません。")
        elif target:
            period = has_period(df[target], df[times[0]])
            if period is not None:
                facts["period"] = "yes" if period else "no"
            rows = df[times[0]].nunique()
            facts["rows"] = size_of(rows)
    elif goal == "predict" and times and numeric_target:
        notes.append(f"日時の列「{times[0]}」があります。この先の値を予測したいなら goal=forecast です。")
    return facts, rows, notes


def label(key: str, value: str, answers: dict) -> str:
    return "分からない" if value == UNSURE else options_of(key, answers).get(value, value)


def show(answers: dict, rows: int | None, found: dict, notes: list[str]) -> None:
    if answers:
        print("ここまでの理解（違っていれば直してもらう）:")
        for key, value in answers.items():
            if key in found and key in WORTH_SHOWING:
                worth, goals = WORTH_SHOWING[key]
                if value != worth or answers.get("goal") not in goals:
                    continue
            text = f"{rows:,}件" if key == "rows" and rows is not None else label(key, value, answers)
            print(f"- {key}={value}: {text}" + ("（データから）" if key in found else ""))
    for note in notes:
        print(note if note.startswith(("内訳", "変換時", "前提")) else f"確認: {note}")
    stop = advice(answers)
    if stop:
        print("\n薦める手法なし:", stop)
        return
    question = next_question(answers)
    if question:
        key, _, text, options = question
        print(f"\n次に聞くこと [{key}]: {text}")
        for value, meaning in options.items():
            print(f"- {value}: {meaning}")
        print(f"- {UNSURE}: 分からない")
        return

    chosen, dropped = rank(load_specs(), answers, rows)
    if not chosen:
        need = min((spec.get("min_rows", 0) for spec, _ in dropped), default=0)
        print(f"\n薦める手法なし: {rows}件では少なすぎます。この目的には、最低でも{need}件が必要です。")
        print("データを増やすか、目的を見直すことを相談してください。")
        return
    top, spec, good, bad = chosen[0]
    print(f"\n推薦: {spec['id']}（{spec['name']}）\n  内容: {spec['summary']}")
    print("  理由:", " / ".join(good))
    if bad:
        print("  注意:", " / ".join(bad))
    for score, other, good, bad in [item for item in chosen[1:] if item[0] > 0][:2]:
        print(f"次点: {other['id']}（{other['name']}）" + ("※僅差" if top - score <= 1 else "") + " 向く場合=" + "、".join(other["good_for"][:2])
              + (f" / 注意={bad[0]}" if bad else ""))
    if dropped:
        print("除外:", "、".join(f"{spec['id']}（{reason}）" for spec, reason in dropped))
    for when, text in TYPE_ADVICE:
        if matches(when, answers):
            print("項目の種類への助言:", text)
    vague = [key for key, value in answers.items() if value == UNSURE]
    if vague:
        print(f"未確定: {', '.join(vague)}。分かると推薦が変わることがある、と伝える")
    if answers["goal"] in FIRST:
        print("下調べに使える手法:", FIRST[answers["goal"]])
    if answers["goal"] in NEXT:
        print("予測のあとに使える手法:", NEXT[answers["goal"]])
    if spec["input"] is None:
        print(f"進め方: 診断と変換はせず、D/references/{spec['id']}/REFERENCE.md を読んで実行する")
    print("始める前に確かめること:", CHECKS[answers["goal"]])


def problems() -> list[str]:
    """fit の書き間違いと、答えの全ての組み合わせで行き止まりや同点がないかを調べる（check_skill.py が使う）。"""
    specs, found = load_specs(), []
    for spec in specs:
        fit = spec.get("fit", {})
        if not any(key.startswith("goal=") for key in fit):
            found.append(f"{spec['id']}: method.json の fit に goal=... がありません")
        for key, text in fit.items():
            for part in key.split("&"):
                name, _, value = part.partition("=")
                if value != UNSURE and value not in options_of(name, {}):
                    found.append(f"{spec['id']}: fit の '{part}' は scripts/recommend.py にない答えです")
            if not re.match(r"(x .+|[+-]\d+( .+)?)$", text):
                found.append(f"{spec['id']}: fit の '{key}' は「+3 理由」「-2 注意」「x 除く理由」の形にしてください")
    if found:
        return found
    winners = set()

    def walk(answers):
        question = None if advice(answers) else next_question(answers)
        if question:
            for value in [*question[3], UNSURE]:
                walk({**answers, question[0]: value})
        elif not advice(answers):
            free = [key for key in FACTS if key not in answers]
            for extra in itertools.product(*([None, *FACTS[key]] for key in free)):
                full = {**answers, **{k: v for k, v in zip(free, extra) if v}}
                chosen, _ = rank(specs, full)
                text = " ".join(f"{k}={v}" for k, v in full.items())
                if not chosen or not chosen[0][2]:
                    found.append(f"推薦か理由がありません: {text}")
                elif len(chosen) > 1 and chosen[0][0] == chosen[1][0]:
                    found.append(f"推薦が同点です: {text}（{chosen[0][1]['id']} と {chosen[1][1]['id']}）")
                else:
                    winners.add(chosen[0][1]["id"])

    walk({})
    found += [f"{spec['id']}: どの答えでも推薦されません。method.json の fit を見直してください" for spec in specs if spec["id"] not in winners]
    return found[:20]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("answers", nargs="*", metavar="項目=答え")
    parser.add_argument("--data", help="ユーザーのデータ")
    parser.add_argument("--target", help="予測したい列")
    parser.add_argument("--sheet", help="Excelのシート名")
    names = lambda text: [name.strip() for name in text.split(",") if name.strip()]  # noqa: E731
    parser.add_argument("--categorical", type=names, default=[], help="区分だと確かめた列（カンマ区切り）")
    parser.add_argument("--numeric", type=names, default=[], help="量だと確かめた列（カンマ区切り）")
    parser.add_argument("--drop", type=names, default=[], help="使わないと決めた列（カンマ区切り）")
    parser.add_argument("--auto", action="store_true", help="質問せず、残りの項目を unsure として薦める（任されたとき）")
    args = parser.parse_intermixed_args()
    answers, rows = read_answers(args.answers)
    found, notes = {}, []
    if args.data:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            facts, counted, notes = facts_from(args, answers)
        rows = counted if "rows" in facts else rows
        # 件数はデータを優先し、ほかはユーザーの答えを優先する
        found = {k: v for k, v in facts.items() if k in ("rows", "pairs") or answers.get(k, UNSURE) == UNSURE}
        answers.update(found)
    while args.auto and not advice(answers) and (question := next_question(answers)):
        answers[question[0]] = UNSURE
    show(answers, rows, found, notes)


if __name__ == "__main__":
    main()
