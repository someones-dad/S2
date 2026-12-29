# 動的計画法（順に決める問題の、最善の決め方）

変換は要らない。費用や期限の数字は推測せず、ユーザーに確かめる。

```bash
python D/references/dynamic-programming/scripts/solve.py demand.csv --problem inventory --order-cost 500 --hold-cost 2 --short-cost 40 --out results
```

| 問題 | `--problem` | 表の形 | 主な指定 |
|---|---|---|---|
| 発注計画 | `inventory` | 1行＝1期。需要の列 | `--demand 列 --order-cost 固定費 --hold-cost 保管費 --short-cost 欠品の損失`、`--spread 需要のぶれ`、`--stock`、`--capacity`、`--lot` |
| 配分 | `allocate` | 1行＝1対象。列名が配る量、値が成果 | `--budget 合計` |
| 仕事の順番 | `schedule` | 所要時間・期限の列 | `--time 列 --due 列 --weight 列` |
| 回る順番 | `route` | 1行目が出発点 | `--xy x,y`（緯度・経度なら `--xy 緯度,経度 --latlon`） |

表の一部だけなら `--where 系列=渋谷店`。時系列予測の `forecast.csv` は `--demand 予測` で発注計画に渡せる。

上にない問題は、`D/examples/custom_model.py` を写して書き、`--model my_problem.py` で渡す。実行するのは、自分で書いたか中身を確かめた .py だけ。

判定、単純な決め方との比較、決め方は出力に全て出る。`results/report.html` を案内する。運のある問題では、状態ごとの最善の行動が `policy.csv` にある。

- 状態が上限を超えたら、`--lot` などの単位を粗くする。順番決めが19件以上なら `mcts` を使う。
- 前提にした費用と需要を必ず報告する。見積もりが怪しい数字は、変えて解き直し、決め方が変わるかを見る。
