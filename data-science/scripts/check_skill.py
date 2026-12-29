"""スキルの構成が配布できる状態かを確認する（必須ファイル、仕様の値、リンク切れ）。"""
import json
import re
from pathlib import Path

import build_index

ROOT = Path(__file__).resolve().parent.parent
ALLOWED = {"layout": {"tabular_2d", "sequence_3d", "series_2d"}, "categorical": {"codes", "onehot"},
           "missing": {"allow", "impute"}, "scaling": {"none", "standard"}, "dtype": {"float32", "float64"}}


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
        spec_path = folder / "method.json"
        if spec_path.is_file():
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            if spec.get("id") != folder.name:
                problems.append(f"{folder.name}: method.json の id がフォルダ名と違います")
            for key, values in ALLOWED.items():
                if spec.get("input", {}).get(key) not in values:
                    problems.append(f"{folder.name}: input.{key} は {sorted(values)} から選んでください")
    index = ROOT / "index.html"
    if not problems and (not index.is_file() or index.read_text(encoding="utf-8") != build_index.render()):
        problems.append("index.html が最新ではありません。scripts/build_index.py を実行してください")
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
