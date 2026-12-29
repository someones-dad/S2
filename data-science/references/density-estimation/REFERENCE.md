# 確率密度推定

変換は要らない。元の表をそのまま渡す。

```bash
python D/references/density-estimation/scripts/analyze.py data.csv --column 購入額 --out results
python D/references/density-estimation/scripts/analyze.py data.csv --column 購入額 --between 1000,3000 --out results
```

- 確率を聞かれたら `--between 下,上`。片側だけなら、データの最小・最大より外の値を入れる。
- 選ばれた方法と、範囲の確率を伝える。データの外側の確率は当てにしない。
- 山が2つなら `kernel-density`、型の値が要るなら `maximum-likelihood` へ進む。
- `density.csv` に曲線の値がある。

判定と主な数字は出力に全て出る。ユーザーには `results/report.html` を案内する。
