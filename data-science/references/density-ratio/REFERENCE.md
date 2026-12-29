# 密度比推定

変換は要らない。元の表をそのまま渡す。

```bash
python D/references/density-ratio/scripts/analyze.py 学習.csv --compare 運用.csv --out results
python D/references/density-ratio/scripts/analyze.py customers.csv --by 解約 --base いいえ --target はい --column 契約月数,月額 --out results
```

- 先に書いたファイルが基準。学習・回答者側を基準、合わせたい側を相手にする。
- `weights_base.csv` に基準の各行の重み、`ratio_other.csv` に相手の各行の倍率がある。
- 実質的な件数が大幅に少なければ、重みを使わないよう勧める。
- どの列が違うかの説明には `kl-divergence` を使う。
- 列は、偏りに関係する数列に絞る（`--column`）。

判定と主な数字は出力に全て出る。ユーザーには `results/report.html` を案内する。
