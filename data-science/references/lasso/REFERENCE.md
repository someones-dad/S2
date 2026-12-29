# ラッソ回帰（変数を絞り込む）

```bash
python D/references/lasso/scripts/train.py --data prepared --out results
python D/references/lasso/scripts/predict.py 新データ --model results --out output.csv
```

判定、指標、残った変数、選ばれた割合、注意は出力に全て出る。ユーザーには `results/report.html` を案内する。全変数の一覧は `coefficients.csv`。

- 「選ばれた割合」は、データを引き直して100回学習したうち、係数が0にならなかった割合。80%未満の変数は、重要と言い切らない。
- 外れた変数を「無関係」と言わない。似た変数の片方だけが残ることが多い。
- 残った変数は予測に役立つもので、原因とは限らない。
- 似た変数をどれも残したい → `ridge`。曲がった関係の注意が出た → `lightgbm`。どちらも変換からやり直す。
- 新データの予測にも、学習時と同じ列が全て要る。列を減らして運用するなら、残った変数だけの表で変換からやり直す。

正則化の強さは検証データで自動で選ばれる（誤差がほぼ同じなら、変数が少ないほう）。変えるときだけ `--penalty 0.1`。
