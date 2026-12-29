# 数理最適化（制約の中で、最も良い組み合わせ）

変換は要らない。目的（何を最大・最小にするか）、制約、整数かどうかをユーザーに確かめてから実行する。

**1行＝1つの選択肢の表**なら、そのまま渡す。

```bash
python D/references/optimization/scripts/solve.py projects.csv --value 利益 --limit "費用<=150" --limit "人数<=20" --group "分類<=4" --out results
```

- `--goal min` で最小化。`--type` は binary（選ぶか選ばないか。既定）/ integer（個数）/ continuous（量）。
- `--limit` は列の合計、`--group` は区分ごとの数、`--count "<=5"` は選ぶ数。`--lower` / `--upper` は1つごとの下限・上限の列。

**割り当て・輸送・シフト・混合など**は、`problem.json` を作って渡す。変数が多ければPythonで生成する。

```json
{"goal": "min",
 "variables": [{"name": "倉庫1→店A", "value": 4, "min": 0, "max": 50, "type": "integer"}],
 "constraints": [{"name": "店Aの需要", "terms": {"倉庫1→店A": 1, "倉庫2→店A": 1}, "min": 30}]}
```

「Aを選ぶならBも」は、`{"A": 1, "B": -1}` の `max` を0にする。固定費は、使うかどうかのbinary変数を足して表す。

判定、採用したもの、制約の使い具合は出力に全て出る。`results/report.html` を案内する。

- 解なしのときは、どの制約をどれだけゆるめれば解けるかが出る。どれをゆるめるかはユーザーに決めてもらう。
- 「1割増やすと」の変化が大きい制約を、見直す価値がある点として伝える。
- 入れた数字と制約、省いた条件を必ず報告する。
