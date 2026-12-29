# 母集団平均

変換は要らない。元の表をそのまま渡す。

```bash
python D/references/population-mean/scripts/analyze.py 全社員.csv --column 残業時間 --margin 1 --out results
```

- 使う前に「このデータは対象の全てか」を確かめる。一部なら `sample-mean`。
- 平均と中央値が離れているという注意が出たら、両方を伝える。
- 抜き取りの件数を聞かれたら、許せる誤差を尋ねて `--margin` に渡す。

判定と主な数字は出力に全て出る。ユーザーには `results/report.html` を案内する。
