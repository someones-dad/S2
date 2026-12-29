"""学習済みのTransformerで、新しい文字列を変換する。

例: python predict.py new.csv --model results --out converted.csv
    python predict.py --text "令和5年3月4日" --model results
"""
from __future__ import annotations

import argparse
from pathlib import Path

import train  # 共通の部品と検索パスの設定を兼ねる
import ds_common as ds
import model as tf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", nargs="?")
    parser.add_argument("--text", action="append", help="変換したい文字列（複数回指定できる）")
    parser.add_argument("--model", required=True, help="train.py の出力フォルダ")
    parser.add_argument("--source", help="入力の列名（省略時は学習時と同じ列名）")
    parser.add_argument("--sheet")
    parser.add_argument("--out", default="converted.csv")
    parser.add_argument("--beam", type=int)
    args = parser.parse_args()
    path = Path(args.model) / "model.npz"
    if not path.is_file():
        ds.fail(f"{args.model} に学習済みモデル（model.npz）がありません。")
    if not args.data and not args.text:
        ds.fail("変換するファイルか、--text を指定してください。")
    model, tokenizer, info = tf.load(path)
    beam = args.beam or info["beam"]
    if args.text:
        for source, (result, sure) in zip(args.text, train.translate_all(model, tokenizer, args.text, info["max_out"], beam)):
            print(f"{source} → {result}（確信度 {sure:.2f}）{unknown(tokenizer, source)}")
        return
    df, _, _ = ds.load_any(args.data, args.sheet)
    column = args.source or info["source"]
    if df is None or column not in df:
        ds.fail(f"列 '{column}' がありません。--source で入力の列を指定してください。")
    keep = df[column].notna() & (df[column].astype(str).str.strip() != "")
    sources = df.loc[keep, column].map(train.text).tolist()
    result = train.translate_all(model, tokenizer, sources, info["max_out"], beam)
    name = f"予測_{info['target']}"
    df.loc[keep, name] = [r[0] for r in result]
    df.loc[keep, "確信度"] = [round(r[1], 4) for r in result]
    odd = [bool(unknown(tokenizer, s)) for s in sources]
    df.loc[keep, "要確認"] = ["学習データにない文字や語" if o else "確信度が低い" if r[1] < .9 else "" for o, r in zip(odd, result)]
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    strange = sum(odd)
    print(f"変換しました: {len(sources)}件 → {Path(args.out).resolve()}")
    print(f"  確信度0.9未満: {sum(r[1] < .9 for r in result)}件（低いものから、人が確かめる）")
    if strange:
        print(f"注意: 学習データにない{'文字' if tokenizer.unit == 'char' else '語'}を含む入力が{strange}件あります。確信度が高くても信頼できません（「要確認」の列に印）。")
    if (~keep).any():
        print(f"注意: 空欄の{(~keep).sum()}行は変換していません。")


def unknown(tokenizer, source) -> str:
    odd = [t for t in tokenizer.cut(tokenizer.unit, source) if t not in tokenizer.index]
    return f" 注意: 学習データにない「{'、'.join(odd)}」を含むため、信頼できません" if odd else ""


if __name__ == "__main__":
    main()
