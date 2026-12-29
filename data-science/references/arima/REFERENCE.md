# ARIMA（周期のない時系列のこの先を予測）

1行＝1時点の表に、時刻の列と予測する列があればよい。`--window` は使わない。

```bash
python D/references/data-conversion/scripts/convert.py データ --method arima --target 売上 --time-col 日付 --out prepared
python D/references/arima/scripts/train.py --data prepared --out results --steps 14
```

- 店舗などが複数 → 変換に `--group-col 店舗`。明細や、間隔がふぞろいのデータ → 変換に `--freq day`（hour / week / month）と `--aggregate sum`（または mean）。
- `--steps` は予測する時点数。ユーザーに確かめる。
- 次数は自動で選ばれる。指定があるときだけ `--order 1,1,1`（p,d,q）。
- 新しいデータが増えたら、全期間で変換からやり直す。`predict.py` はない。

判定、誤差、80%の幅、先の予測、型は出力に全て出る。ユーザーには `results/report.html` を案内する。予測値は `forecast.csv`。

- 予測は必ず幅と一緒に伝える。「これまでと同じ動きが続けば」の前提で、値上げや催事などの予定は含まない。
- 「上回れませんでした」なら、単純な予測を使うことを勧める。
- 「規則性が残っています」→ 周期があるなら `sarima` で変換からやり直す。
- はっきりした周期の注意が出たら、`sarima` か `holt-winters` と比べ、MAEが小さいほうを使う。
- 天気や価格の影響も使いたいなら、窓を作って `lightgbm` で比べる。
