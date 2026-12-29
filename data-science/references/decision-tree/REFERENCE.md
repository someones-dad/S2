# 決定木

```bash
python D/references/decision-tree/scripts/train.py --data prepared --out results
python D/references/decision-tree/scripts/predict.py 新データ --model results --out output.csv
```

判定、指標、ルール（学習データでの値 → テストでの値）、注意は出力に全て出る。ユーザーには `results/report.html` を案内する。木の図とルールの一覧がある。

- ルールは値の高い順・低い順の代表を2〜4個、日常の言葉で伝える。学習とテストの値が大きく違うルールや、テストの件数が少ないルールは勧めない。
- 条件は「当てはまる人に多い」という関連で、原因とは言わない。
- 読みやすさを優先するなら `--max-leaves 6`。少人数だけに当てはまるルールを避けるなら `--min-leaf 50`。
- 「最初の質問が変わりやすい」と出たら、似た働きの変数がある。ルールは一例と伝える。
- 精度が足りないと言われたら、`random-forest` か `lightgbm` で変換からやり直し、同じ指標で比べる。
