# 尖度

変換は要らない。元の表をそのまま渡す。

```bash
python D/references/kurtosis/scripts/analyze.py returns.csv --column 変化率 --out results
```

- 値だけでなく「正規分布と比べて極端な値が出やすい・出にくい」と言い換えて伝える。
- 1件で大きく変わるという注意が出たら、その値が正しいかを先に確かめる。
- 200件未満なら、参考にとどめる。
- 0を正規分布とする値。3を基準にした資料と比べるときは3を足す。

判定と主な数字は出力に全て出る。ユーザーには `results/report.html` を案内する。
