"""必要なPythonライブラリがそろい、実際に読み込めるかを確認する。"""
import importlib
import sys

import ds_common


def main() -> None:
    if sys.version_info < (3, 10):
        ds_common.fail(f"Python 3.10以上が必要です（現在 {sys.version.split()[0]}）")
    # 不足の確認は ds_common の読み込み時に済んでいる。ここでは実際に動くかを確かめる
    versions = [f"{name} {importlib.import_module(name).__version__}"
                for name in ("numpy", "pandas", "sklearn", "matplotlib")]
    versions.append(f"lightgbm {ds_common.import_lightgbm().__version__}")
    print(f"準備完了: Python {sys.version.split()[0]}, {', '.join(versions)}")


if __name__ == "__main__":
    main()
