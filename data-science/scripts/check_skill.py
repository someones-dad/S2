"""スキルの構成が配布できる状態かを確認する（必須ファイル、仕様の値、リンク切れ）。"""
import json
import re
from pathlib import Path

import build_index
import recommend

ROOT = Path(__file__).resolve().parent.parent
ALLOWED = {"layout": {"tabular_2d", "sequence_3d", "series_2d"}, "categorical": {"codes", "onehot"},
           "missing": {"allow", "impute"}, "scaling": {"none", "standard"}, "dtype": {"float32", "float64"}}

# 手法の解説は、どれも同じ表題を同じ順に並べる（手法ごとの小見出しは h4 を使う）
HEADINGS = """1. 概要 / 1.1 ひとことで言うと / 1.2 どんなときに使うか / 1.3 基本情報
2. 手法 / 2.1 仕組み / 2.2 計算式と計算例 / 2.3 精度を左右するポイント
3. メリット / 3.1 強み / 3.2 得意なデータ形式 / 3.3 得意なシチュエーション
4. デメリット / 4.1 弱み / 4.2 苦手なデータ形式 / 4.3 苦手なシチュエーション
5. 活用事例 / 5.1 活用シチュエーション / 5.2 具体例
6. 他の手法との使い分け
7. 結果の読み方 / 7.1 レポートの見方 / 7.2 誤解しやすい点
8. このスキルでの実行 / 8.1 Claudeへの頼み方 / 8.2 コマンドと主な設定
9. 用語""".replace("\n", " / ").split(" / ")


def heading_problem(text: str) -> str:
    """解説の表題が決まった並びと違うとき、最初に違う場所を返す。"""
    found = re.findall(r"<h[23][^>]*>(.*?)</h[23]>", text)
    for i in range(max(len(found), len(HEADINGS))):
        want, got = (x[i] if i < len(x) else "（なし）" for x in (HEADINGS, found))
        if want != got:
            return f"表題が統一の並びと違います: 「{want}」のところが「{got}」です"
    empty = re.search(r"<h3[^>]*>([^<]*)</h3>\s*<h[23]", text)
    return f"「{empty[1]}」の本文がありません" if empty else ""


def main() -> None:
    problems = []
    for folder in sorted(p for p in (ROOT / "references").iterdir() if p.is_dir()):
        for name in ("REFERENCE.md", "guide.html"):
            if not (folder / name).is_file():
                problems.append(f"{folder.name}: {name} がありません")
        reference = folder / "REFERENCE.md"
        if reference.is_file() and len(reference.read_text(encoding="utf-8")) > 1500:
            problems.append(f"{folder.name}/REFERENCE.md: 1500文字を超えています（AIの入力を節約するため短くする）")
        if not list(folder.glob("scripts/*.py")):
            problems.append(f"{folder.name}: scripts/ にプログラムがありません")
        guide = folder / "guide.html"
        if guide.is_file():
            text = guide.read_text(encoding="utf-8")
            for link in re.findall(r'(?:src|href|poster)="([^"#]+)"', text):
                if not link.startswith("http") and not (folder / link).is_file():
                    problems.append(f"{folder.name}/guide.html: リンク先がありません: {link}")
            if ".mp4" not in text:
                problems.append(f"{folder.name}/guide.html: 動画がありません")
            for anchor in re.findall(r'href="#([^"]+)"', text):
                if f'id="{anchor}"' not in text:
                    problems.append(f"{folder.name}/guide.html: 目次の行き先がありません: {anchor}")
            if (folder / "method.json").is_file() and heading_problem(text):  # データ変換は手法ではないため対象外
                problems.append(f"{folder.name}/guide.html: {heading_problem(text)}")
        spec_path = folder / "method.json"
        if spec_path.is_file():
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            if spec.get("id") != folder.name:
                problems.append(f"{folder.name}: method.json の id がフォルダ名と違います")
            for key, values in ALLOWED.items() if spec.get("input", {}) is not None else ():  # null は、変換を使わない手法
                if spec.get("input", {}).get(key) not in values:
                    problems.append(f"{folder.name}: input.{key} は {sorted(values)} から選んでください")
    problems += recommend.problems()
    problems += build_index.problems()
    index = ROOT / "index.html"
    if not problems:
        stages, specs = build_index.load()
        old = [n for n in specs if build_index.guide_with_block(n, stages, specs) != (ROOT / "references" / n / "guide.html").read_text(encoding="utf-8")]
        if old or not index.is_file() or index.read_text(encoding="utf-8") != build_index.render():
            problems.append("index.html か、解説の「どんなときに使うか」が最新ではありません。scripts/build_index.py を実行してください")
        text = index.read_text(encoding="utf-8") if index.is_file() else ""
        problems += [f"index.html: リンク先がありません: {link}" for link in sorted(set(re.findall(r'(?:src|href|poster)="([^"#]+)', text)))
                     if not (ROOT / link).is_file()]
    head = (ROOT / "SKILL.md").read_text(encoding="utf-8").split("---")[1]
    description = re.search(r"^description: (.+)$", head, re.M)
    if not re.search(r"^name: [a-z0-9-]+$", head, re.M) or not description or len(description[1]) > 1024:
        problems.append("SKILL.md: name か description が不正です（descriptionは1024文字まで）")
    if len((ROOT / "SKILL.md").read_text(encoding="utf-8")) > 2500:
        problems.append("SKILL.md: 2500文字を超えています（AIの入力を節約するため短くする）")
    print("\n".join(problems) if problems else "問題はありません。")
    raise SystemExit(bool(problems))


if __name__ == "__main__":
    main()
