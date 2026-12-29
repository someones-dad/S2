# 最尤法

変換は要らない。元の表をそのまま渡す。

```bash
python D/references/maximum-likelihood/scripts/analyze.py data.csv --column 寿命 --out results
python D/references/maximum-likelihood/scripts/analyze.py data.csv --column 寿命 --dist weibull --above 1000 --out results
```

- 型は省略してよい。ユーザーが指定したら `--dist`。
- 「超える確率」を聞かれたら `--above 値`。
- 選ばれた型の名前だけでなく、何が言えるか（平均、超える割合）を伝える。
- 「どの型も合わない」「山が2つ」のときは `kernel-density` へ。
- まだ起きていない事例（壊れていない製品など）を除いたデータか確かめる。

判定と主な数字は出力に全て出る。ユーザーには `results/report.html` を案内する。
