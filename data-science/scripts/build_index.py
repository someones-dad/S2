"""全リファレンスの解説を一覧にした index.html を作る。手法を追加・変更したら実行する。

例: python build_index.py
"""
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS = {"regression": "数値の予測", "binary": "2つに分類", "multiclass": "3つ以上に分類",
         "clustering": "似たものどうしのグループ分け", "dimension_reduction": "多くの変数の要約", "anomaly": "異常の候補探し", "forecast": "時系列のこの先の予測",
         "optimize": "制約の中での最適な組み合わせ", "sequential": "順に決める問題の最適な決め方",
         "sequence": "文字列を、別の文字列に変換"}
GROUPS = {"数値の予測・分類": {"regression", "binary", "multiclass"}, "時系列の予測": {"forecast"},
          "グループ分け・要約・異常の発見": {"clustering", "dimension_reduction", "anomaly"}, "文字列の変換": {"sequence"},
          "最適な決め方を求める": {"optimize", "sequential"}}


def entry(folder: Path, title: str, summary: str, details: str = "") -> str:
    """1件分の見出し・説明・静止画。静止画は guide.html の最初の動画のものを使う。"""
    base = f"references/{folder.name}"
    guide = (folder / "guide.html").read_text(encoding="utf-8")
    poster = re.search(r'poster="([^"]+)"', guide)
    movies = guide.count("<video")
    image = f'<img src="{base}/{poster[1]}" alt="" width="1280" height="720">' if poster else ""
    return f"""    <a class="entry" href="{base}/guide.html">
      {image}
      <div>
        <h3>{html.escape(title)}</h3>
        <p>{html.escape(summary)}</p>
{details}        <p class="count">動画{movies}本つきの解説を開く</p>
      </div>
    </a>
"""


def render() -> str:
    methods = dict.fromkeys(GROUPS, "")
    for path in sorted((ROOT / "references").glob("*/method.json")):
        spec = json.loads(path.read_text(encoding="utf-8"))
        details = "".join(f"        <p><b>{label}</b>: {html.escape('、'.join(values))}</p>\n" for label, values in (
            ("できること", [TASKS.get(t, t) for t in spec["tasks"]]), ("向くデータ", spec["good_for"])))
        group = next(name for name, tasks in GROUPS.items() if tasks & set(spec["tasks"]))
        methods[group] += entry(path.parent, spec["name"], spec["summary"], details)
    common = entry(ROOT / "references" / "data-conversion", "データ変換",
                   "表・時系列・画像などの入力を、各手法が受け取れる次元・長さ・型にそろえる方法。予測・グループ分けなどの手法で、最初に行う。")
    return f"""<!doctype html>
<!-- scripts/build_index.py が作るファイル。直接編集しない -->
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>データサイエンス 解説一覧</title>
<link rel="stylesheet" href="assets/guide.css">
</head>
<body>
  <main class="index">
    <h1>データサイエンス 解説一覧</h1>
    <p class="lead">手法の仕組みを、動画と文章で説明しています。見たい項目を選んでください。</p>
{"".join(f"    <h2>{name}</h2>{chr(10)}{body}" for name, body in methods.items())}    <h2>共通の準備</h2>
{common}  </main>
</body>
</html>
"""


if __name__ == "__main__":
    (ROOT / "index.html").write_text(render(), encoding="utf-8")
    print("作成しました:", ROOT / "index.html")
