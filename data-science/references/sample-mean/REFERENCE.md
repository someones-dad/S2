# 標本平均

変換は要らない。元の表をそのまま渡す。

```bash
python D/references/sample-mean/scripts/analyze.py survey.csv --column 満足度 --out results
python D/references/sample-mean/scripts/analyze.py survey.csv --column 満足度 --by 店舗 --out results
```

- 平均だけでなく、95%の幅を必ず伝える。
- 「差があるとは言えない」は「差がない」ではない。
- グループの比較は `--by 列`、基準との比較は `--against 値`。
- データの選び方（無作為か、答えた人だけか）を確かめ、偏りがあれば結論を弱める。

判定と主な数字は出力に全て出る。ユーザーには `results/report.html` を案内する。
