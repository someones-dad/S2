# Holt-Winters法（時系列のこの先を予測）

変換の指定がほかの手法と違う。1行＝1時点の表に、時刻の列と予測する列があればよい。`--window` は使わない。

```bash
python D/references/data-conversion/scripts/convert.py データ --method holt-winters --target 売上 --time-col 日付 --out prepared
python D/references/holt-winters/scripts/train.py --data prepared --out results --steps 14
```

- 店舗などが複数 → 変換に `--group-col 店舗`。明細や、間隔がふぞろいのデータ → 変換に `--freq day`（hour / week / month）と `--aggregate sum`（または mean）。
- `--steps` は予測する時点数。ユーザーに確かめる。周期は間隔から自動（日=7、月=12など）。違うときは `--season 時点数`。
- 新しいデータが増えたら、全期間で変換からやり直す。`predict.py` はない。

判定、誤差、80%の幅、先の予測は出力に全て出る。ユーザーには `results/report.html` を案内する。予測値は `forecast.csv`。

- 予測は必ず幅と一緒に伝える。幅は「これまでと同じ動きが続けば」の前提で、値上げや催事などの予定は含まない。予定があるかをユーザーに確かめる。
- 「上回れませんでした」なら、単純な予測を使うことを勧める。
- 天気や価格の影響も使いたいなら、窓を作って `lightgbm` か `linear` で比べる。
- 日次データでも、1年周期の季節は扱わない。年末などが期間に入るなら伝える。
