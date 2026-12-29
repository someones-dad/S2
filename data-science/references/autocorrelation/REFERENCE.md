# 自己相関

変換は要らない。元の表をそのまま渡す。

```bash
python D/references/autocorrelation/scripts/analyze.py sales.csv --column 売上 --time-col 日付 --where 店舗=渋谷店 --out results
```

- 1本の系列にしてから渡す。店舗などが混ざる表は `--where 列=値` で絞る。
- 見つかった周期は `stl` の `--period` や、`sarima`・`holt-winters` の季節の長さに使う。
- 「なかなか減らない」と出たら `adf-test` へ。
- どの棒も偶然の範囲なら、過去だけからの予測は難しいと伝える。
- `acf.csv` に各ラグの値がある。

判定と主な数字は出力に全て出る。ユーザーには `results/report.html` を案内する。
