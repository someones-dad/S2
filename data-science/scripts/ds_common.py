"""全リファレンスで共有する部品（読み込み、手法一覧、作図設定、LightGBMの読み込み）。"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
REFERENCES = SKILL_DIR / "references"

# 色覚の違いがあっても見分けやすい順に並べた配色。順番を変えずに使う。
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SUB, GRID, PALE = "#191919", "#666666", "#e4e4e4", "#cce3fd"


def fail(message: str) -> None:
    """利用者が直せる問題を、トレースバックなしで伝えて終了する。"""
    raise SystemExit(f"エラー: {message}")


def check_packages() -> None:
    """不足があれば、長いトレースバックの代わりに導入方法だけを示す。"""
    needed = {"numpy": "numpy", "pandas": "pandas", "scipy": "scipy", "sklearn": "scikit-learn", "matplotlib": "matplotlib",
              "lightgbm": "lightgbm", "openpyxl": "openpyxl", "pyarrow": "pyarrow"}
    missing = [name for module, name in needed.items() if importlib.util.find_spec(module) is None]
    if missing:
        fail(f"ライブラリが不足しています: {', '.join(missing)}\n"
             f"導入: 仮想環境のpython -m pip install -r '{SKILL_DIR / 'requirements.txt'}'")


check_packages()


def load_methods() -> dict[str, dict]:
    methods = {}
    for path in sorted(REFERENCES.glob("*/method.json")):
        spec = json.loads(path.read_text(encoding="utf-8"))
        spec["dir"] = path.parent
        methods[spec["id"]] = spec
    return methods


def get_method(method_id: str) -> dict:
    methods = load_methods()
    if method_id not in methods:
        fail(f"手法 '{method_id}' はありません。使える手法: {', '.join(methods) or 'なし'}")
    return methods[method_id]


def keep_leading_zeros(read):
    """読み込み時に整数へ変わった列のうち、"0012" のような番号の列を文字に戻す。"""
    import pandas as pd

    df = read()
    integers = [i for i, name in enumerate(df.columns) if pd.api.types.is_integer_dtype(df[name])
                or (pd.api.types.is_float_dtype(df[name]) and df[name].isna().any())]
    if integers:
        text = read(usecols=integers, dtype=str)
        for name in text.columns:
            if text[name].str.match(r"^0\d+$", na=False).any():
                df[name] = text[name]
    return df


def read_csv_auto(path: Path, sep: str):
    """UTF-8で読めなければ、日本語Excelで多いCP932として読む。"""
    import pandas as pd

    for encoding in ("utf-8-sig", "cp932"):
        try:
            return keep_leading_zeros(lambda **kw: pd.read_csv(path, sep=sep, encoding=encoding, **kw))
        except UnicodeDecodeError:
            continue
    fail(f"{path.name} の文字コードを判別できません。UTF-8で保存し直してください。")


def load_any(path: str | Path, sheet=None):
    """ファイルを読み、(DataFrame, None, None) か (None, 配列X, 配列yまたはNone) を返す。"""
    import numpy as np
    import pandas as pd

    path = Path(path)
    if not path.is_file():
        fail(f"ファイルが見つかりません: {path}")
    ext = path.suffix.lower()
    if ext in (".csv", ".txt"):
        return read_csv_auto(path, ","), None, None
    if ext == ".tsv":
        return read_csv_auto(path, "\t"), None, None
    if ext in (".xlsx", ".xls", ".xlsm"):
        return keep_leading_zeros(
            lambda **kw: pd.read_excel(path, sheet_name=0 if sheet is None else sheet, **kw)), None, None
    if ext in (".parquet", ".pq"):
        return pd.read_parquet(path), None, None
    if ext in (".json", ".jsonl", ".ndjson"):
        return pd.read_json(path, lines=ext != ".json", dtype=False, convert_dates=False), None, None
    if ext == ".npy":
        # allow_pickle=False: 受け取ったファイルに任意のコードを実行させない
        return None, np.load(path, allow_pickle=False), None
    if ext == ".npz":
        data = np.load(path, allow_pickle=False)
        if "X" not in data:
            fail(f".npzには 'X' という名前の配列が必要です（含まれる名前: {', '.join(data.files)}）")
        return None, data["X"], data["y"] if "y" in data else None
    fail(f"対応していない形式です: {ext}（対応: csv, tsv, xlsx, parquet, json, jsonl, npy, npz）")


def guess_task(y, windowed: bool = False) -> str:
    """目的変数から課題の種類を推定する。推定結果は必ず表示し、--task で上書きできる。"""
    import pandas as pd

    y = pd.Series(y).dropna()
    unique = y.nunique()
    if unique <= 2:
        return "binary"
    if not pd.api.types.is_numeric_dtype(y):
        return "multiclass"
    integer_like = bool((y == y.round()).all())
    if integer_like and unique <= 20 and unique / len(y) < 0.05 and not windowed:
        return "multiclass"
    return "regression"


def import_lightgbm():
    """LightGBMを読み込む。

    macOSでOpenMP(libomp)が未導入だと読み込みに失敗する。その場合は、
    scikit-learnに同梱されたlibompを使う設定で、同じコマンドを一度だけ起動し直す。
    そのため、必ず処理の最初に呼ぶこと。
    """
    try:
        import lightgbm
        return lightgbm
    except ModuleNotFoundError:
        fail("lightgbm がありません。pip install -r requirements.txt を実行してください。")
    except OSError as error:
        spec = importlib.util.find_spec("sklearn")
        bundled = Path(spec.submodule_search_locations[0]) / ".dylibs" if spec else None
        if (sys.platform == "darwin" and "libomp" in str(error) and bundled
                and (bundled / "libomp.dylib").exists() and not os.environ.get("DS_LIBOMP_RETRY")):
            old = os.environ.get("DYLD_LIBRARY_PATH")
            env = dict(os.environ, DS_LIBOMP_RETRY="1",
                       DYLD_LIBRARY_PATH=f"{bundled}:{old}" if old else str(bundled))
            sys.stdout.flush()
            os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], env)
        fail(f"LightGBMを読み込めません。macOSでは `brew install libomp` で解決することがあります。\n{error}")


def short(value: float) -> str:
    """指数表記を避け、読みやすい桁数にする（2022 → 2,022、0.01234 → 0.0123）。"""
    return f"{value:,.0f}" if 1000 <= abs(value) < 1e12 else f"{value:.3g}"


def setup_plot():
    """日本語フォントと図の体裁を設定し、matplotlib.pyplotを返す。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    candidates = ["Hiragino Sans", "Yu Gothic", "Meiryo", "Noto Sans CJK JP", "Noto Sans JP",
                  "IPAexGothic", "IPAGothic", "TakaoGothic", "Hiragino Maru Gothic Pro"]
    font = next((name for name in candidates if name in installed), None)
    if font is None:
        print("警告: 日本語フォントが見つからず、図の文字が□になる可能性があります"
              "（Linuxでは fonts-noto-cjk などを導入してください）。", file=sys.stderr)
    plt.rcParams.update({
        "font.family": [font, "DejaVu Sans"] if font else ["DejaVu Sans"],
        "axes.unicode_minus": False, "text.color": INK, "axes.labelcolor": SUB,
        "axes.edgecolor": "#bbbbbb", "xtick.color": SUB, "ytick.color": SUB,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    return plt
