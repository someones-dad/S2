"""解説資料をブラウザで開く。開けない環境では、場所と手動で開くコマンドを示す。

例: python open_guide.py             （全手法の一覧）
    python open_guide.py lightgbm    （手法の解説）
"""
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    guides = {p.parent.name: p for p in sorted((ROOT / "references").glob("*/guide.html"))}
    name = sys.argv[1] if len(sys.argv) > 1 else None
    if name and name not in guides:
        raise SystemExit(f"エラー: '{name}' の解説はありません。選べる名前: {', '.join(guides)}")
    page = guides[name] if name else ROOT / "index.html"
    try:
        if sys.platform == "win32":
            import os
            os.startfile(page)
        else:
            opener = "open" if sys.platform == "darwin" else "xdg-open"
            subprocess.run([opener, str(page)], check=True, capture_output=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        command = {"darwin": f"open {shlex.quote(str(page))}", "win32": f'start "" "{page}"'}.get(
            sys.platform, f"xdg-open {shlex.quote(str(page))}")
        print("ブラウザを自動で開けませんでした。次のどちらかで開いてください。")
        print(f"  ファイル: {page}\n  コマンド: {command}")
        raise SystemExit(1)
    print("ブラウザで開きました:", page)


if __name__ == "__main__":
    main()
