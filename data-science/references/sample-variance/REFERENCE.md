# 標本分散

変換は要らない。元の表をそのまま渡す。

```bash
python D/references/sample-variance/scripts/analyze.py data.csv --column 対応時間 --out results
python D/references/sample-variance/scripts/analyze.py data.csv --column 対応時間 --by 担当 --out results
```

- 伝えるときは、分散より標準偏差（元と同じ単位）を使う。
- 件数nで割る値。一部のデータから全体を推定するなら `unbiased-variance`。
- 大きさの違う列どうしは、変動係数で比べる。
- 一部の値がばらつきの大半を占めるという注意が出たら、その値を確かめる。

判定と主な数字は出力に全て出る。ユーザーには `results/report.html` を案内する。
