"""解説一覧 index.html（処理の流れ）と、各解説の「1.2 どんなときに使うか」を作る。手法を追加・変更したら実行する。

流れと並び順は references/flow.json、手法ごとの使いどきは各 method.json の when と not_for に書く。

例: python build_index.py
"""
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFERENCES = ROOT / "references"
START, END = "<!-- when: scripts/build_index.py が作る -->", "<!-- /when -->"
KINDS = {"know": "統計手法", "shape": "統計手法", "evaluate": "統計手法", "decide": "最適化"}
KIND = {"data-conversion": "前処理", "autocorrelation": "統計手法", "adf-test": "統計手法", "stl": "統計手法", "pca": "統計手法", "arima": "統計手法", "auc": "評価指標", "roc-curve": "評価指標", "shap": "モデルの説明",
        "sarima": "統計手法", "holt-winters": "統計手法", "linear": "統計手法・機械学習"}
# 評価の段階で使う指標。各手法のレポートに自動で出る
METRICS = [("数値の予測", "RMSE、MAE、決定係数", "外れの大きさ。平均を答えるだけの予測と比べる"),
           ("分類", "AUC、PR-AUC、logloss、マクロF1", "見分けられるか、確率が正しいか。当てたい側が少ないときは、正解率だけで判断しない"),
           ("時系列の予測", "過去に戻って予測し直したときの誤差", "「直前の値」「1周期前の値」をそのまま使う予測と比べる"),
           ("グループ分け", "まとまりの良さ、分け方の安定度", "関連のないデータを分けた場合と比べる"),
           ("2つのデータの違い", "KL情報量、密度比", "同じ分布から偶然で出る大きさと比べる")]


def text(value: str) -> str:
    return html.escape(value)


def load() -> tuple[list[dict], dict[str, dict]]:
    """(流れの段階, 手法の一覧) を返す。手法には、段階の番号 stage を付ける。"""
    flow = json.loads((REFERENCES / "flow.json").read_text(encoding="utf-8"))
    specs = {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(REFERENCES.glob("*/method.json"))}
    specs["data-conversion"] = flow["conversion"]
    for i, stage in enumerate(flow["stages"]):
        stage.setdefault("groups", [{"name": "", "methods": stage.get("methods", [])}])
        for group in stage["groups"]:
            for name in group["methods"]:
                if name in specs:
                    specs[name]["stage"] = i
    return flow["stages"], specs


def problems() -> list[str]:
    stages, specs = load()
    listed = [name for stage in stages for group in stage["groups"] for name in group["methods"]]
    found = [f"references/flow.json: {name} という手法はありません" for name in [*listed, *(n for s in stages for n in s["also"])] if name not in specs]
    found += [f"{name}: references/flow.json の、どれか1つの段階に入れてください" for name in specs if listed.count(name) != 1]
    found += [f"{name}: method.json の when（どんなときに使うか）がありません" for name, spec in specs.items() if not spec.get("when")]
    return found


def when_block(name: str, stages: list, specs: dict) -> str:
    """解説の冒頭に入れる、流れの中の位置と、使いどき。"""
    spec = specs[name]
    here = spec["stage"]
    level = "h2" if name == "data-conversion" else "h3"
    title = "どんなときに使うか" if name == "data-conversion" else "1.2 どんなときに使うか"
    steps = "".join(f'<li{" aria-current=" + chr(34) + "step" + chr(34) if i == here else ""}><a href="../../index.html#{s["id"]}">{i + 1}. {s["short"]}</a></li>'
                    for i, s in enumerate(stages))
    items = "".join(f"        <li>{text(w)}</li>\n" for w in spec["when"])
    # 手法idは、解説へのリンクつきの名前に置き換える
    named = lambda m: f'<a href="../{m[0]}/guide.html">{text(re.sub("（.*", "", specs[m[0]]["name"]))}</a>' if m[0] in specs else m[0]  # noqa: E731
    others = "".join(f"        <li>{re.sub(r'[a-z][a-z0-9-]+', named, text(w))}</li>\n" for w in spec.get("not_for", []))
    more = [f'「<a href="../../index.html#{s["id"]}">{s["name"]}</a>」の段階（{text(s["also"][name])}）' for s in stages if name in s["also"]]
    return f"""{START}
    <{level} id="when">{title}</{level}>
    <p>データ分析の流れでは、「<a href="../../index.html#{stages[here]["id"]}">{stages[here]["name"]}</a>」の段階で使います。</p>
    <ol class="steps" aria-label="データ分析の流れ">{steps}</ol>
    <div class="fit">
      <div><b>使うとき</b><ul>
{items}      </ul></div>
      <div><b>ほかの方法がよいとき</b><ul>
{others}      </ul></div>
    </div>
""" + (f"    <p>次の段階でも役立ちます: {'、'.join(more)}。</p>\n" if more else "") + f"    {END}"


def guide_with_block(name: str, stages: list, specs: dict) -> str:
    """いまの解説に、最新の「どんなときに使うか」を入れた文章を返す。"""
    page = (REFERENCES / name / "guide.html").read_text(encoding="utf-8")
    block = when_block(name, stages, specs)
    if START in page:
        return re.sub(re.escape(START) + ".*?" + re.escape(END), lambda _: block, page, count=1, flags=re.S)
    mark = re.search(r'    <h2 id="shape">' if name == "data-conversion" else r'    <h3 id="overview-2">', page)
    return page if mark is None else page[:mark.start()] + "    " + block + "\n" + page[mark.start():]


def entry(name: str, specs: dict, stage: str) -> str:
    """1件分の見出し・説明・使いどき・静止画。静止画は解説の最初の動画のものを使う。"""
    base, spec = f"references/{name}", specs[name]
    guide = (REFERENCES / name / "guide.html").read_text(encoding="utf-8")
    poster = re.search(r'poster="([^"]+)"', guide)
    image = f'<img src="{base}/{poster[1]}" alt="" width="1280" height="720" loading="lazy">' if poster else ""
    items = "".join(f"<li>{text(w)}</li>" for w in spec["when"])
    return f"""      <a class="entry" id="{name}" href="{base}/guide.html">
        {image}
        <div>
          <h4>{text(spec['name'])} <span class="kind">{KIND.get(name, KINDS.get(stage, '機械学習'))}</span></h4>
          <p>{text(spec['summary'])}</p>
          <ul>{items}</ul>
        </div>
      </a>
"""


def section(i: int, stage: dict, specs: dict) -> str:
    body = f"""    <section id="{stage['id']}">
      <h2>{i + 1}. {stage['name']}</h2>
      <p>{text(stage['aim'])}</p>
      <p class="ask"><b>ここで答えを出す問い</b>: {text(stage['question'])}</p>
"""
    if stage["id"] == "evaluate":
        rows = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in METRICS)
        body += f"""      <h3>予測やグループ分けの良し悪しを測る</h3>
      <p>次の指標は、各手法を実行するとレポートに自動で出ます。読み方は、それぞれの解説の「7. 結果の読み方」にあります。</p>
      <div class="scroll key"><table><thead><tr><th>目的</th><th>指標</th><th>見ること</th></tr></thead><tbody>{rows}</tbody></table></div>
"""
    for group in stage["groups"]:
        body += f"      <h3>{group['name']}</h3>\n" if group["name"] else ""
        body += "".join(entry(name, specs, stage["id"]) for name in group["methods"])
    if stage["also"]:
        body += "      <h3>ほかの段階の手法も使えます</h3>\n      <ul>\n" + "".join(
            f'        <li><a href="references/{name}/guide.html">{text(specs[name]["name"])}</a>: {text(use)}</li>\n' for name, use in stage["also"].items()) + "      </ul>\n"
    return body + "    </section>\n"


def render() -> str:
    stages, specs = load()
    toc = "".join(f'    <a href="#{s["id"]}">{i + 1}. {s["name"]}</a>\n' for i, s in enumerate(stages))
    rows = "".join(f'<tr><td><a href="#{s["id"]}">{i + 1}. {s["name"]}</a></td><td>{text(s["question"])}</td><td>'
                   + "、".join(f'<a href="references/{n}/guide.html">{text(re.sub("（.*", "", specs[n]["name"]))}</a>' for g in s["groups"] for n in g["methods"]) + "</td></tr>"
                   for i, s in enumerate(stages))
    video = (ROOT / "assets" / "flow.html").read_text(encoding="utf-8")
    return f"""<!doctype html>
<!-- scripts/build_index.py が作るファイル。直接編集しない -->
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>データ分析の流れと手法の解説</title>
<link rel="stylesheet" href="assets/guide.css">
</head>
<body>
<div class="page">
  <nav aria-label="目次">
    <b>データ分析の流れ</b>
    <a href="#flow">全体の流れ</a>
{toc}    <a href="#start">目的から選ぶ</a>
  </nav>
  <main class="index">
    <h1>データ分析の流れと、手法の解説</h1>
    <p class="lead">データを手にしてから結果を仕事に生かすまでを、7つの段階に分けました。{len(specs)}の解説が、どの段階で、どんなときに使うものかをたどれます。</p>
    <section id="flow">
      <h2>全体の流れ</h2>
{video}      <p>いつも7段階全てを通るわけではありません。たとえば「平均を知りたい」だけなら、1で終わります。評価の結果が悪ければ、前処理や特徴量に戻ってやり直します。</p>
      <div class="scroll"><table><thead><tr><th>段階</th><th>答えを出す問い</th><th>使う手法</th></tr></thead><tbody>{rows}</tbody></table></div>
    </section>
{"".join(section(i, s, specs) for i, s in enumerate(stages))}    <section id="start">
      <h2>目的から選ぶ</h2>
      <p>どの手法がよいか迷ったら、次の順に進めます。Claudeに目的を伝えると、対話しながら選ぶこともできます。</p>
      <div class="scroll"><table><thead><tr><th>したいこと</th><th>進む順番</th></tr></thead><tbody>
{ROUTES}      </tbody></table></div>
    </section>
  </main>
</div>
<script src="assets/guide.js"></script>
</body>
</html>
"""


def route(goal: str, *steps) -> str:
    """目的ごとの道順。手法idは解説へのリンクにし、それ以外はそのまま書く。"""
    _, specs = load()
    name = lambda s: f'<a href="references/{s}/guide.html">{text(re.sub("（.*", "", specs[s]["name"]))}</a>' if s in specs else text(s)  # noqa: E731
    return f"        <tr><td>{goal}</td><td>{' → '.join('か'.join(map(name, s.split('|'))) for s in steps)}</td></tr>\n"


ROUTES = "".join([
    route("解約しそうな人を予測する", "kl-divergence", "data-conversion", "linear", "lightgbm|random-forest", "auc", "shap", "roc-curve", "運用を始めたら、入力の変化を見張る（KL情報量）"),
    route("来月の売上を予測し、発注量を決める", "autocorrelation", "stl", "adf-test", "holt-winters|sarima|arima", "過去に戻って評価", "dynamic-programming|optimization"),
    route("設備の不調の始まりを見つける", "autocorrelation", "stl", "changefinder"),
    route("アンケートの平均に、差があるかを確かめる", "sample-mean", "unbiased-variance"),
    route("顧客をタイプ分けする", "kernel-density", "data-conversion", "pca", "kmeans|hdbscan", "まとまりと安定度で評価"),
    route("めったに起きない大きな損失に備える", "kurtosis", "density-estimation", "maximum-likelihood")])


def main() -> None:
    stages, specs = load()
    for name in specs:
        path = REFERENCES / name / "guide.html"
        page = guide_with_block(name, stages, specs)
        if page != path.read_text(encoding="utf-8"):
            path.write_text(page, encoding="utf-8")
    (ROOT / "index.html").write_text(render(), encoding="utf-8")
    print("作成しました:", ROOT / "index.html")


if __name__ == "__main__":
    if found := problems():
        raise SystemExit("\n".join(found))
    main()
