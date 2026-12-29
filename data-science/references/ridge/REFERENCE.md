# リッジ回帰（係数を抑え、全ての変数を残す）

```bash
python D/references/ridge/scripts/train.py --data prepared --out results
python D/references/ridge/scripts/predict.py 新データ --model results --out output.csv
```

判定、指標、係数と95%区間、正則化なしの誤差、注意は出力に全て出る。ユーザーには `results/report.html` を案内する。元の単位での係数は `coefficients.csv` の「元の単位で1増えたとき」の列にある。

- 正則化なしと誤差がほぼ同じなら、「この件数と変数では、抑える効果は小さい」と伝える。
- 係数は少し0寄りになる。「正確にいくら増えるか」の推定値としては控えめと伝える。原因とは言わない。
- 似た変数は効き目を分け合う。個々の係数ではなく、まとめて解釈する。
- 使う変数を減らしたい → `lasso`。曲がった関係の注意が出た → `lightgbm`。どちらも変換からやり直す。

正則化の強さは検証データで自動で選ばれる。変えるときだけ `--penalty 10`。
