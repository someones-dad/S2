# ランダムフォレスト

```bash
python D/references/random-forest/scripts/train.py --data prepared --out results
python D/references/random-forest/scripts/predict.py 新データ --model results --out output.csv
```

判定、指標、効いた変数、注意は出力に全て出る。ユーザーには `results/report.html` を案内する。変数の値と予測の関係の図もある（多クラス分類を除く）。

- 「効いた変数」は、値を入れ替えたときに誤差が増えた割合。モデルの頼り具合で、原因とは言わない。
- 設定は検証データで自動で選ばれる。`--trees` を増やしても精度はほぼ頭打ちで、時間だけ延びる。

| 注意に出た内容 | 対応 |
|---|---|
| 学習データの範囲を超える値 | 範囲外は予測できない。`linear`、時系列なら `holt-winters` と比べる |
| ほぼ同じ動きの変数 | 重要度を分け合うと伝える。片方を `--drop` して変換し直すと、合わせた重みが分かる |

- ルールとして説明したい → `decision-tree`。精度をさらに上げたい、件数が多い → `lightgbm`。
