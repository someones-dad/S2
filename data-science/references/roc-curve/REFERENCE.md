# ROC曲線

変換は要らない。元の表をそのまま渡す。

```bash
python D/references/roc-curve/scripts/analyze.py results/test_predictions.csv --out results
python D/references/roc-curve/scripts/analyze.py results/test_predictions.csv --cost-miss 5000 --cost-false 500 --out results
```

- 入力は `train.py` の `test_predictions.csv`。ほかの表なら `--actual 列 --positive 値 --column 確率か点数の列`。
- 先に「見逃しと空振りは、どちらがどれだけ痛いか」を聞く。金額なら `--cost-miss` と `--cost-false`、目標なら `--min-found 0.9` か `--max-false 0.05`。答えがなければ指定なしで実行し、仮の決め方だと伝える。
- 成績は「別のデータで使ったときの見込み」のほうを伝える。選ぶ件数と、当たりの割合も添える。
- 値が小さいほど該当しやすい列は `--low`。
- 3種類以上なら `--positive` で1つ選ぶ。数値の予測には使えない。

判定と主な数字は出力に全て出る。ユーザーには `results/report.html` を案内する。
