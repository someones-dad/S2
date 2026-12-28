# LightGBM

```bash
python D/references/lightgbm/scripts/train.py --data prepared --out results
python D/references/lightgbm/scripts/predict.py 新データ --model results --out predictions.csv
```

まず初期設定で実行する。判定、指標、基準との比較、効いた変数、注意は出力に全て出る。ユーザーには `results/report.html` を案内する。

調整は、次に当てはまるときだけ行う。良し悪しは出力の「検証誤差」で比べる。

| 状態 | 対応 |
|---|---|
| 基準を上回れない | 調整より、特徴量・件数・目的の見直しを勧める |
| 精度が高すぎる | 上位の変数が予測時点で手に入るか確認し、`--drop` で変換からやり直す |
| もう少し精度が欲しい | `--tune 30` |
| 学習と検証の誤差の差が大きい | `--params '{"num_leaves": 15, "min_data_in_leaf": 50}'` |
| 外れ値が多い回帰 | `--params '{"objective": "l1", "metric": "l1"}'` |
| 少数クラスを見逃す | 正解率でなくPR-AUCで判断し、0.5以外のしきい値を検討（テストでは決めない） |
| 上昇し続ける時系列 | 学習範囲を超えて予測できない。前期との差か比を目的変数にする |

時系列の予測では過去の値も含めて渡す。最後の行に対する結果が、未来の予測になる。
