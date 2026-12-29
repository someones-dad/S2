# STL分解

変換は要らない。元の表をそのまま渡す。

```bash
python D/references/stl/scripts/analyze.py sales.csv --column 売上 --time-col 日付 --where 店舗=渋谷店 --out results
python D/references/stl/scripts/analyze.py sales.csv --column 売上 --time-col 日付 --where 店舗=渋谷店 --period 7 --out results
```

- 1本の系列にしてから渡す。店舗などが混ざる表は `--where 列=値` で絞る。
- 周期が分かれば `--period`（日ごとの曜日=7、月ごとの年=12、時間ごとの1日=24）。
- 波の幅が水準とともに大きくなるなら、対数を取った列で試す。
- `stl.csv` の「季節を除いた値」は、`changefinder` や `adf-test` に渡せる。
- 予測はしない。先の値が要るなら `holt-winters`・`sarima`。

判定と主な数字は出力に全て出る。ユーザーには `results/report.html` を案内する。
