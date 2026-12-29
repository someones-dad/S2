# k-means（グループ分け）

```bash
python D/references/kmeans/scripts/train.py --data prepared --out results
python D/references/kmeans/scripts/predict.py 新データ --model results --out output.csv
```

正解の列は使わない。変換では `--target` を付けず、分ける目的に関係のない列（ID、地域、結果の列など）を `--drop` で外す。どの列を使うかで結果が決まるため、使う列をユーザーに確かめる。

判定、まとまり、安定度、各グループの特徴は出力に全て出る。ユーザーには `results/report.html` を案内する。各行のグループは `clusters.csv` にある。

- 「はっきりしたグループは見つかりませんでした」なら、グループに名前を付けて実在するように語らない。列の見直しか、形を問わない `hdbscan` を勧める。
- 特徴を示す変数からグループの呼び名を提案し、解釈であると添える。
- 数を変えるときは `--k 4`。まとまりがほぼ同じ数があれば、使い道に合うほうを選んでもらう。
- 数件だけのグループができたら外れ値を疑い、`isolation-forest` での確認を勧める。
