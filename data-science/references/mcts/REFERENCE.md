# モンテカルロ木探索（多すぎる組み合わせから、良い決め方を探す）

変換は要らない。小さな問題（18件までの順番、発注計画、配分）は、最善が求まる `dynamic-programming` を先に使う。

```bash
python D/references/mcts/scripts/solve.py places.csv --problem route --xy x,y --out results
```

| 問題 | `--problem` | 表の形 | 主な指定 |
|---|---|---|---|
| 発注計画 | `inventory` | 1行＝1期。需要の列 | `--demand 列 --order-cost 固定費 --hold-cost 保管費 --short-cost 欠品の損失`、`--spread 需要のぶれ`、`--stock`、`--capacity`、`--lot` |
| 配分 | `allocate` | 1行＝1対象。列名が配る量、値が成果 | `--budget 合計` |
| 仕事の順番 | `schedule` | 所要時間・期限の列 | `--time 列 --due 列 --weight 列` |
| 回る順番 | `route` | 1行目が出発点 | `--xy x,y`（緯度・経度なら `--xy 緯度,経度 --latlon`） |

ゲームや上にない問題は、`D/examples/custom_model.py` を写して書き、`--model my_game.py` で渡す。実行するのは、自分で書いたか中身を確かめた .py だけ。

判定、単純な決め方との比較、最初の手の候補、決め方は出力に全て出る。`results/report.html` を案内する。

- 答えは「見つかった中で最も良いもの」。最善とは言わない。
- 「単純な決め方のほうが良い」と出たら、そちらを勧める。
- 改善の余地をみるときは `--simulations 20000 --seconds 300`。`--seed` を変えて結果が揺れるなら、まだ足りない。
- 運のある問題と対戦では、最初の1手だけを決める。結果が出たら、その状態から始まる問題に直して解き直す。
- 30か所を超える経路だけの問題は、経路専用のソルバーのほうが良い答えを出しやすいと伝える。
