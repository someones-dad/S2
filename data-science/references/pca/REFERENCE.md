# 主成分分析（変数の要約）

```bash
python D/references/pca/scripts/train.py --data prepared --out results
python D/references/pca/scripts/predict.py 新データ --model results --out output.csv
```

正解の列は使わない。変換では `--target` を付けず、IDや結果の列を `--drop` で外す。

判定、残る情報の割合、各軸と変数の相関は出力に全て出る。ユーザーには `results/report.html` を案内する。各行の値は `scores.csv`、相関の全体は `loadings.csv` にある。

- 軸の名前は、相関の強い変数から提案する。解釈であることと、根拠の変数を添える。符号の＋−に良し悪しはない。
- 残る情報の割合を必ず伝える。低ければ、図に写っていない違いがあると説明する。
- 「まとめる利点はほとんどありません」なら、軸を解釈しない。
- 軸の数を決めたいときは `--components 2`。
- グループ分けが目的なら `kmeans` を使う。
