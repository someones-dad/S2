# カルバック・ライブラー情報量

変換は要らない。元の表をそのまま渡す。

```bash
python D/references/kl-divergence/scripts/analyze.py 先月.csv --compare 今月.csv --out results
python D/references/kl-divergence/scripts/analyze.py customers.csv --by 解約 --base いいえ --target はい --column 契約月数,プラン --out results
```

- 先に書いたファイルが基準。過去・学習データを基準にする。
- 違いの大きい列の順に、何が増え何が減ったかを伝える。値だけを伝えない。
- 偶然の範囲の中なら「違いがあるとは言えない」。
- 会員番号など種類の多い列は、`--column` で外す。
- 違いを直したい、変わった行を見たいなら `density-ratio`。

判定と主な数字は出力に全て出る。ユーザーには `results/report.html` を案内する。
