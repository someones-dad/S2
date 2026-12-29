# カーネル密度推定

変換は要らない。元の表をそのまま渡す。

```bash
python D/references/kernel-density/scripts/analyze.py data.csv --column 来店時刻 --out results
python D/references/kernel-density/scripts/analyze.py data.csv --column 所要時間 --by 曜日 --lower 0 --out results
```

- 時間・金額など負にならない列は `--lower 0` を付ける。
- 山が2つ以上なら、分ける列がありそうかをユーザーに尋ね、`--by 列` で確かめる。
- 件数が少ないときの小さな山は、偶然の可能性を伝える。
- `density.csv` に曲線の値がある。

判定と主な数字は出力に全て出る。ユーザーには `results/report.html` を案内する。
