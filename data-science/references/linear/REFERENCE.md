# 線形モデル（回帰は線形回帰、分類はロジスティック回帰）

```bash
python D/references/linear/scripts/train.py --data prepared --out results
python D/references/linear/scripts/predict.py 新データ --model results --out output.csv
```

判定、指標、係数と95%区間、注意は出力に全て出る。ユーザーには `results/report.html` を案内する。元の単位での係数は `coefficients.csv` の「元の単位で1増えたとき」の列にある。

- 係数は「他の変数が同じなら」の変化。原因とは言わない。区間が0をまたぐ変数は、向きが不明と伝える。
- 分類の係数は対数オッズ。`e^係数` 倍と言い換えて説明する。

| 注意に出た内容 | 対応 |
|---|---|
| 直線では表しきれない | `--method lightgbm` で変換からやり直し、同じ指標で比べる |
| ほぼ同じ動きの変数 | どちらを残すかユーザーに確かめ、`--drop` で変換からやり直す |
| 件数が少ない | 係数より判定を重視する。変数を減らすことを勧める |

正則化の強さは自動で選ばれる。変えるときだけ `--penalty 10`。
