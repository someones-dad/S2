# Isolation Forest（異常検知）

```bash
python D/references/isolation-forest/scripts/train.py --data prepared --out results
python D/references/isolation-forest/scripts/predict.py 新データ --model results --out output.csv
```

正解の列は使わない。変換では `--target` を付けず、IDや、異常と関係のない列を `--drop` で外す。

判定、上位の候補と理由、注意は出力に全て出る。ユーザーには `results/report.html` を案内する。全行のスコアは `anomalies.csv` にある。

- 候補の件数は `--rate`（初期値0.01）で決めた数。「異常が○件あった」とは言わず、確認すべき候補として伝える。
- 最大スコアが0.6以下なら、はっきりした異常はないと伝える。
- 珍しいことと悪いことは違う。理由の変数を示し、業務上おかしいかをユーザーに確かめる。
- 確認できる件数が決まっていれば、それに合わせて `--rate` を変える。
- 異常かどうかの正解の列が十分にあるなら、`lightgbm` での分類を勧める。
