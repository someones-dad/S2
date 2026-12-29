# ADF検定（単位根検定）

変換は要らない。元の表をそのまま渡す。

```bash
python D/references/adf-test/scripts/analyze.py sales.csv --column 売上 --time-col 日付 --where 店舗=渋谷店 --out results
```

- 1本の系列にしてから渡す。店舗などが混ざる表は `--where 列=値` で絞る。
- 「定常」という言葉は「元の水準へ戻る動き」と言い換える。
- 提案された差分の回数は、`arima` の設定の確認に使う。
- 季節の波が強ければ `stl`、途中で水準が変わっていれば `changefinder` を先に使う。

判定と主な数字は出力に全て出る。ユーザーには `results/report.html` を案内する。
