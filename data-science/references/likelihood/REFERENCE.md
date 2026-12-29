# 尤度

変換は要らない。元の表をそのまま渡す。

```bash
python D/references/likelihood/scripts/analyze.py visits.csv --column 購入 --dist bernoulli --values 0.05,0.08 --out results
python D/references/likelihood/scripts/analyze.py weights.csv --column 重さ --dist normal --values 500,505 --out results
```

- `--values` は必須。ユーザーが挙げた仮説の値を入れる。候補がなければ `maximum-likelihood`。
- 「仮説が正しい確率」と言わない。「AはBの何倍、このデータに合う」と伝える。
- 比が1に近ければ、決められないと伝える。
- どの仮説も最も合う値から遠いなら、そのことを先に伝える。

判定と主な数字は出力に全て出る。ユーザーには `results/report.html` を案内する。
