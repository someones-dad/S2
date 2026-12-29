# データサイエンススキル

データの診断、手法の選択、形の変換、解析、解説までを行うClaude用のスキルです。
このフォルダ `data-science` をそのまま配布すれば使えます。

## 導入

1. `data-science` フォルダを、次のどちらかに置きます。
   - 自分の全プロジェクトで使う: `~/.claude/skills/data-science`
   - 特定のプロジェクトで使う: `プロジェクト/.claude/skills/data-science`
2. Python 3.10以上の環境に、必要なライブラリを入れます。

   ```bash
   python -m pip install -r requirements.txt
   ```

3. 環境を確認します。

   ```bash
   python scripts/check_env.py
   ```

## 使い方

Claudeに、データと知りたいことを伝えます。

- 「customers.csv で解約しそうな人を予測して」（手法はスキルが提案します）
- 「sales.csv の売上をLightGBMで予測して」（手法を指定します）
- 「日ごとの売上から、来月の売上を予測して」
- 「顧客をタイプ分けして」「おかしな取引がないか調べて」（正解の列は不要です）
- 「LightGBMの仕組みを教えて」（解説資料をブラウザで開きます）

| 手法 | できること |
|---|---|
| LightGBM | 数値の予測、分類。表データの第一候補 |
| 線形モデル | 数値の予測、分類。少量データや、係数での説明に |
| 決定木 | 数値の予測、分類。判断のルールを文章と図で示す |
| ランダムフォレスト | 数値の予測、分類。調整なしで安定した精度 |
| Holt-Winters法 | 日・週・月ごとの値の履歴から、この先を予測 |
| k-means | グループ分け。全員をどこかに分ける |
| HDBSCAN | グループ分け。数を決めず、外れ値も分ける |
| 主成分分析 | 多くの変数を少数の軸に要約 |
| Isolation Forest | 異常・外れ値の候補探し |

`/data-science` と入力して直接呼び出すこともできます。

## 解説資料

**[index.html](index.html)** をダブルクリックすると、全手法の解説一覧が開きます。動画を含め、インターネット接続なしで見られます。
個別の解説は `references/手法名/guide.html` です。

HTMLだけを取り出すと動画と体裁が失われます。フォルダごと配ってください。

## 試す

架空のサンプルデータを作れます。

```bash
python examples/make_sample_data.py sample
```

## AIの入力を節約する仕組み

Claudeが読むのは、入口の `SKILL.md` と、選んだ手法の `REFERENCE.md` だけです。
プログラムは実行するだけ、`guide.html` と動画は人が見るだけなので、手法を増やしても1回の解析で読む量はほとんど増えません。

## 手法を増やす

[references/ADDING_A_METHOD.md](references/ADDING_A_METHOD.md) を参照してください。
