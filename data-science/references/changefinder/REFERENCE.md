# ChangeFinder

変換は要らない。元の表をそのまま渡す。

```bash
python D/references/changefinder/scripts/analyze.py sensor.csv --column 振動 --time-col 時刻 --out results
python D/references/changefinder/scripts/analyze.py results/stl.csv --column 季節を除いた値 --out results
```

- 1本の系列にしてから渡す。店舗などが混ざる表は `--where 列=値` で絞る。
- 曜日などの波があれば、先に `stl` を使い、`stl.csv` の「季節を除いた値」を渡す。
- 変化した時点と、前後で何が変わったか（水準・ばらつき）を伝え、その時期の出来事を尋ねる。
- 「なし」でも、小さな変化は否定できないと伝える。
- 1時点だけの異常は `isolation-forest` か `stl` の残り。

判定と主な数字は出力に全て出る。ユーザーには `results/report.html` を案内する。
