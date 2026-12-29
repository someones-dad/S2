# 手法の追加

`references/<手法id>/` を作り、`references/flow.json` の、分析の流れのどれか1つの段階に手法idを書く。候補の判定には自動で加わり、`SKILL.md` の変更は要らない。
人が読む一覧 `index.html` と、各解説の「1.2 どんなときに使うか」は、最後に `scripts/build_index.py` が作る。手では書かない。

```
references/<手法id>/
├── method.json          要件と入力仕様
├── REFERENCE.md         Claudeが読む手順。解析のたびに読まれるので1500文字以内
├── guide.html           人が読む解説（動画つき）
├── assets/              動画(.mp4)と、同名の静止画(.jpg)
└── scripts/
    ├── train.py など    解析プログラム
    └── make_videos.py   動画を作るプログラム
```

## 1. method.json

`references/lightgbm/method.json` を写して書き換える。`tasks` は、正解を使う手法なら `regression` / `binary` / `multiclass` から選ぶ。
正解を使わない手法は `requires_target` を `false` にし、`clustering` などの名前を付ける（新しい名前は `scripts/profile_data.py` の `TASKS` に加える）。
`when` に、使いどきを「〜したいとき」の形で3つ書く。`not_for` には、ほかの方法がよい場合と、その手法idを書く。どちらも解説と一覧に載る。
別の段階でも役立つ手法は、`flow.json` のその段階の `also` に、使い方とともに書く。
`input` は次の値から選ぶ。変換プログラムがこれを読んで、データの形を合わせる。

| 項目 | 値 | 選び方 |
|---|---|---|
| `layout` | `tabular_2d` / `sequence_3d` / `series_2d` | 時点の並びを直接扱う手法（LSTMなど）は `sequence_3d`。系列を丸ごと受け取る手法（ARIMAなど）は `series_2d`（時点数, 系列数） |
| `categorical` | `codes` / `onehot` | 番号の大小を意味として扱ってしまう手法（線形回帰、SVMなど）は `onehot` |
| `missing` | `allow` / `impute` | 欠損を受け付けない手法は `impute` |
| `scaling` | `none` / `standard` | 距離や勾配降下を使う手法は `standard` |
| `dtype` | `float32` / `float64` | 深層学習は `float32`、それ以外は `float64` |

`fit` は、対話で手法を薦めるときの点数と理由。`項目=答え` ごとに `"+3 理由"`（向く）、`"-2 注意"`（向かない）、`"x 理由"`（除外）と書く。`goal=...` は必須。`goal=predict&rows=small` のように条件を重ねられる。
項目と答えの一覧、質問の文は `scripts/recommend.py` の `QUESTIONS` と `FACTS`。`types`（連続値とカテゴリの混ざり方）と `levels`（種類の多いカテゴリ）はファイルから調べる。距離で分ける手法のようにカテゴリが苦手なら、`types=category` に注意を書く。今の質問で区別できない手法なら、質問を足す。点検では、全ての答えの組み合わせで、推薦が1つに決まることと、どの手法も薦められる場面があることを確かめる。

これ以外の形が必要な手法では、先に `convert.py` を拡張する。
データから学ばず、問題の定義から計算する手法（最適化など）や、文字列を直接読む手法（transformer）、平均や分布などの調査（`tasks` は `describe`）は `input` を `null` にし、`min_rows` は書かない。変換を通さず、手法のプログラム（`scripts/solve.py` や `train.py`）が元の表を直接読む。

## 2. 解析プログラム

- 入力は `convert.py` の出力フォルダ（`X.npy`, `y.npy`, `split.npy`, `meta.json`）。独自に元データを読まない。
- 評価・予測・レポートは `scripts/evaluation.py` の部品を使う。見本は、正解を使う手法が `references/linear/`、使わない手法が `references/kmeans/`、時系列の手法が `references/holt-winters/`。木の手法は `scripts/trees.py`、グループ分けは `scripts/groups.py`、係数の足し算で予測する手法は `scripts/linear_models.py`、時系列は `scripts/forecasting.py`（バックテストと判定）、順に決める問題は `scripts/decisions.py` も使える。
- 平均・分布・周期などの調査は、`scripts/stats_tools.py` の `Study`（引数、読み込み、レポート、短い出力）と `scripts/distributions.py`（分布の型）を使う。見本は `references/sample-mean/` と、時系列の `references/autocorrelation/`。
- テストデータは最後の評価だけに使い、単純な基準と比べる。正解を使わない手法では、関連を壊したデータと比べるなど、偶然でないことを確かめる。時系列では、過去の時点に立った予測を繰り返して確かめる。
- `scripts/ds_common.py` の `setup_plot()`（日本語フォント）と `fail()`（分かりやすいエラー）を使う。
- 追加のライブラリは `requirements.txt` と、`scripts/ds_common.py` の `check_packages()` に加える。
- 画面への出力もClaudeの入力になる。判定、主な指標、注意だけを短く出し、詳細はファイルに保存する。
- 仕組みの説明は `guide.html` に書き、`REFERENCE.md` には実行と判断に要ることだけを書く。

## 3. 動画と解説

- `scripts/video_kit.py` の `Movie` に場面を並べて作る。`references/lightgbm/scripts/make_videos.py` が見本。
- 図は模式図より、小さなデータで実際に計算した結果を描く。1場面で伝えることは1つにする。
- 動画にしにくい全体図や比較は、静止図にして `<figure class="figure">` で載せる。見本は `references/transformer/scripts/make_figures.py`。
- 一覧ページの全体の流れの動画は `scripts/make_flow_video.py` で作る。
- 場面ボタンは、動画を作ると `guide.html` に自動で入る。空の `<ol class="chapters">` を置いておく。
- `guide.html` は `references/lightgbm/guide.html` を写して書き換える。体裁は `assets/guide.css` を共有する。
- 「1.3 基本情報」の見出しには `id="overview-2"` を付ける。その直前に「1.2 どんなときに使うか」が自動で入る。
- 表題（`h2` と `h3`）は、文言も順番も全手法で同じにする。一覧は `scripts/check_skill.py` の `HEADINGS`。手法ごとの小見出しは `h4` にする。
- 当てはまる内容がない項目も省かず、その旨を1行書く。
- 「5.2 具体例」は想定例と明記する。実在の企業の事例は、出典を確かめられるときだけ載せる。

## 4. 確認

```bash
python SKILL_DIR/scripts/build_index.py
python SKILL_DIR/scripts/check_skill.py
python SKILL_DIR/examples/make_sample_data.py 作業フォルダ/sample
```

解説一覧の更新と構成の確認のあと、サンプルデータで変換から評価までを通す。動画は全場面を目で見て、文字の重なりがないことを確かめる。
