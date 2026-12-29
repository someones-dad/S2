# 不偏分散

変換は要らない。元の表をそのまま渡す。

```bash
python D/references/unbiased-variance/scripts/analyze.py sample.csv --column 重さ --out results
python D/references/unbiased-variance/scripts/analyze.py sample.csv --column 重さ --by 機械 --out results
```

- 標準偏差とその95%の幅で伝える。件数が少ないと幅が広いことも伝える。
- ばらつきの差は `--by 列`。「差があるとは言えない」は「同じ」ではない。
- 対象の全てのデータなら `sample-variance`。

判定と主な数字は出力に全て出る。ユーザーには `results/report.html` を案内する。
