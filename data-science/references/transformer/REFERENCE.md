# Transformer（文字列を、別の文字列に変換する）

変換は要らない。入力と正しい出力の列がある表を、そのまま渡す。数千組ほしい（最低200組）。規則をはっきり書ける変換なら、置き換えのプログラムのほうが確実だと先に伝える。

```bash
python D/references/transformer/scripts/train.py dates.csv --source 入力の列 --target 出力の列 --out results
python D/references/transformer/scripts/predict.py new.csv --model results --out converted.csv
```

- 1件ずつ試すときは `predict.py --text "R5.3.4" --model results`。
- 空白で区切った単語を単位にするなら `--unit word`（初期値は1文字ずつ）。
- 学習は数分かかる。時間がかかりそうなら、背景で実行する。
- 論文と同じ構造を、小さくして手元のCPUで動かす。自由な文章の翻訳・要約・対話には使えない。

## 判断

- 判定で「超えたとは言えない」と出たら、使わないことを勧める。
- 「歩数の上限」「時間の上限」で終わったら、`--steps 12000 --seconds 900` で延ばす。
- 間違いが特定の書き方に集中していれば、その例を増やすよう勧める。効果が足りなければ `--d-model 128`。
- 発散したら `--lr-factor 0.5`。
- テストの一致率を見ながら設定を選び直さない。変えたら、その旨を伝える。

## 報告

完全一致率と95%区間 → 単純な基準との差 → 間違いの例と傾向 → 注意点 → `results/report.html` と解説の場所。確信度の低いものは人が確かめるよう伝える。学習データにない書き方では、自信を持って間違える。注意の図は手がかりで、理由の証明ではない。
