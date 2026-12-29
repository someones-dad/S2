# HDBSCAN（密度によるグループ分け）

```bash
python D/references/hdbscan/scripts/train.py --data prepared --out results
python D/references/hdbscan/scripts/predict.py 新データ --model results --out output.csv
```

正解の列は使わない。変換では `--target` を付けず、分ける目的に関係のない列を `--drop` で外す。種類の少ない列（区分や0〜5回の回数など）は、値ごとに機械的に分かれる原因になるので、数値が中心の列に絞り、使う列をユーザーに確かめる。

判定、まとまりの強さ、各グループの特徴、外れ値の件数は出力に全て出る。ユーザーには `results/report.html` を案内する。各行の結果は `clusters.csv` にある。

- 「見つかりませんでした」「偶然の可能性」なら、グループが実在するように語らない。便宜的な区分でよければ `kmeans` を提案する。
- 「値ごとに分かれています」と出たら、その列を外して変換からやり直す。
- 外れ値は「どのグループにも属さない」という意味。異常とは限らない。異常を探す目的なら `isolation-forest`。
- グループが細かすぎれば `--min-size` を大きく、大きすぎれば小さくする。
- グループの呼び名は特徴から提案し、解釈であると添える。
