# AUC

変換は要らない。元の表をそのまま渡す。

```bash
python D/references/auc/scripts/analyze.py results/test_predictions.csv --out results
python D/references/auc/scripts/analyze.py results_a/test_predictions.csv --compare results_b/test_predictions.csv --out results
```

- 入力は `train.py` の `test_predictions.csv`。ほかの表なら `--actual 列 --positive 値 --column 確率か点数の列`。
- モデルの比較は、同じ元データ・同じ分割の予測どうしだけ。差が偶然の範囲なら「差があるとは言えない」と伝え、単純なほうを薦める。
- 「2人並べると何割で正しく順位を付けるか」と言い換える。正解率と混同しない。
- 地域や店などのグループがあれば `--by 列` で、効いていない所を探す。
- 3種類以上は、指定なしで種類ごとに出る。
- しきい値を決めるのは `roc-curve`。

判定と主な数字は出力に全て出る。ユーザーには `results/report.html` を案内する。
