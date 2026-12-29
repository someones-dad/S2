"""自分で問題を書くときの見本。動的計画法（dynamic-programming）と木探索（mcts）の --model に渡す。

石取りゲーム: 21個の石から、交互に1〜3個を取る。最後の1個を取ったほうが勝ち。
"""
title = "石取りゲーム"
cost = False  # 費用を小さくしたい問題なら True にし、費用を負の報酬で返す


def start():
    return (21, 0)  # (残りの石, 手番)。状態は、この先を決めるのに必要なことを全て含める


def actions(s):
    return [k for k in (1, 2, 3) if k <= s[0]]  # 空のリストなら終わり


def step(s, k):
    left = s[0] - k
    reward = (1 if s[1] == 0 else -1) if left == 0 else 0  # 報酬は、常に先手（0）から見た値
    return [(1.0, (left, 1 - s[1]), reward)]  # 結果が運で変わるなら、(確率, 次の状態, 報酬) を並べる


def player(s):  # 対戦でなければ、この関数は書かない
    return s[1]


def describe(s, k):
    return f"{'先手' if s[1] == 0 else '後手'}が{k}個取る（残り{s[0] - k}個）"
