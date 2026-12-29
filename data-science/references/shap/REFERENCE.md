# SHAP

学習済みモデルの予測の理由を調べる。使えるのは linear / ridge / lasso / decision-tree / random-forest / lightgbm の `train.py` の出力。モデルがなければ、先に予測の手順で学習し、精度を確かめる。

```bash
python D/references/shap/scripts/analyze.py customers.csv --model results --out shap
python D/references/shap/scripts/analyze.py customers.csv --model results --row 12 --out shap
```

- 渡すのは変換前の元の表。`--model` は `train.py` の `--out`。
- 1件の理由は `--row 行番号`（見出しの次の行が0。複数可）。会員番号などで聞かれたら、行番号に直す。
- 新しい数件だけを説明するときは `--background 学習に使った表` を付ける。
- 3種類以上の分類は `--class 値`。
- 「平均の何%から、何が何ポイント動かして、何%になった」と、効いた順に3つほど伝える。
- 原因とは言わない。「値を変えれば結果が変わる」とも言わない。
- 似た変数の注意が出たら、2つを合わせて読む。
- 結果のあとで決まる列が上位なら、`--drop` で変換からやり直す。
- 精度の低いモデルでは、理由を現実の説明に使わない。

判定と主な数字は出力に全て出る。ユーザーには `shap/report.html` を案内する。
