# SARIMA（周期のある時系列のこの先を予測）

1行＝1時点の表に、時刻の列と予測する列があればよい。`--window` は使わない。

```bash
python D/references/data-conversion/scripts/convert.py データ --method sarima --target 売上 --time-col 日付 --out prepared
python D/references/sarima/scripts/train.py --data prepared --out results --steps 14
```

- 店舗などが複数 → 変換に `--group-col 店舗`。明細や、間隔がふぞろいのデータ → 変換に `--freq day`（hour / week / month）と `--aggregate sum`（または mean）。
- `--steps` は予測する時点数。ユーザーに確かめる。周期は間隔から自動（日=7、月=12など）。違うときは `--season 時点数`。
- 次数は自動で選ばれる。指定があるときだけ `--order 1,1,1,0,1,1`（p,d,q,P,D,Q）。
- 新しいデータが増えたら、全期間で変換からやり直す。`predict.py` はない。

判定、誤差、80%の幅、先の予測、型は出力に全て出る。ユーザーには `results/report.html` を案内する。予測値は `forecast.csv`。

- 予測は必ず幅と一緒に伝える。「これまでと同じ動きが続けば」の前提で、値上げや催事などの予定は含まない。
- 「上回れませんでした」なら、単純な予測を使うことを勧める。
- 「規則性が残っています」→ 別の周期や、ほかの変数の影響を疑う。
- `holt-winters` も同じ時点・同じ指標で確かめている。迷ったら両方を試し、MAEが小さいほうを使う。差が小さければ、説明しやすい `holt-winters` でよい。
- 天気や価格の影響も使いたいなら、窓を作って `lightgbm` で比べる。
