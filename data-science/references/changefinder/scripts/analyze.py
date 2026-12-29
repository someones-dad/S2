"""ChangeFinder: 時系列を先頭から順に学びながら、動き方が変わった時点（変化点）を見つける。

例: python analyze.py sensor.csv --column 振動 --time-col 時刻 --out results
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ds_common as ds  # noqa: E402
from stats_tools import Study  # noqa: E402

import numpy as np  # noqa: E402

CAP = 3.0


def sdar(x: np.ndarray, rate: float, order: int, cap=np.inf) -> np.ndarray:
    """忘れながら学ぶ自己回帰モデル（SDAR）。直前までの学習から見た、各時点の意外さ（−log 確率密度）を返す。

    x は (系列の数, 時点数)。複数の系列を同時に計算する。cap は、1時点の外れ（標準偏差の何倍か）を数える上限。
    """
    B, n = x.shape
    mean, cov = x[:, :1 + order].mean(1), np.zeros((B, order + 1))
    cov[:, 0] = x.var(1) + 1e-12
    variance, score = cov[:, 0].copy(), np.zeros((B, n))
    place = abs(np.subtract.outer(np.arange(order), np.arange(order)))
    for t in range(order, n):
        past = x[:, t - order:t][:, ::-1]
        # 直前までに学んだモデルで予測し、外れ方を採点する
        R = cov[:, place] + 1e-6 * cov[:, :1, None] * np.eye(order)
        weight = np.linalg.solve(R, cov[:, 1:, None])[:, :, 0]
        gap = x[:, t] - mean - (weight * (past - mean[:, None])).sum(1)
        score[:, t] = .5 * np.log(2 * np.pi * variance) + np.minimum(gap ** 2 / variance, cap ** 2) / 2
        # 新しい値を rate の重みで取り込み、古い情報を少しずつ忘れる
        mean = (1 - rate) * mean + rate * x[:, t]
        away = x[:, t] - mean
        cov = (1 - rate) * cov + rate * away[:, None] * np.concatenate([away[:, None], past - mean[:, None]], 1)
        cov[:, 0] = np.maximum(cov[:, 0], 1e-12)
        variance = np.maximum((1 - rate) * variance + rate * gap ** 2, 1e-12)
    score[:, :order] = score[:, order:order + 1]
    return score


def smooth(v: np.ndarray, k: int) -> np.ndarray:
    """直近k時点の平均。先頭は、ある分だけで平均する。"""
    total = np.cumsum(v, axis=1)
    total[:, k:] = total[:, k:] - total[:, :-k].copy()
    return total / np.minimum(np.arange(1, v.shape[1] + 1), k)


def change_score(x: np.ndarray, rate=.02, order=2, width=15) -> tuple[np.ndarray, np.ndarray]:
    """(外れ値の点数, 変化点の点数)。1段目の点数をならし、もう一度学ばせて、続けて意外な所だけを残す。"""
    x = np.atleast_2d(x)
    # 一瞬だけの大きな外れを変化と間違えないよう、変化点の計算では1時点の外れを標準偏差のCAP倍までしか数えない
    return sdar(x, rate, order), smooth(sdar(smooth(sdar(x, rate, order, CAP), width), rate, order), max(2, width // 2 + 1))


def quiet_copies(x: np.ndarray, order: int, rng, count: int) -> np.ndarray:
    """変化のない系列を作る。元の系列の動き方をまねた自己回帰モデルに、外れを並べ替えて流し込む。"""
    d = x - np.median(x)
    A = np.column_stack([d[order - k - 1:len(d) - k - 1] for k in range(order)])
    # 変化の前後をまたいで学ばないよう、差の小さい時点だけで係数を決める
    step = abs(np.diff(x, prepend=x[0]))[order:]
    use = step <= np.quantile(step, .95)
    # 水準の変化に引きずられないよう、移動平均からの外れで係数を推定する
    k = max(11, len(x) // 20)
    local = np.convolve(np.pad(x, (k // 2, k - 1 - k // 2), "edge"), np.ones(k) / k, "valid")
    e = x - local
    A = np.column_stack([e[order - j - 1:len(e) - j - 1] for j in range(order)])
    w = np.linalg.lstsq(A[use], e[order:][use], rcond=None)[0]
    if abs(np.roots(np.r_[1, -w])).max() >= .98:
        w = w * .9
    left = e[order:] - A @ w
    left = left - np.median(left)
    n = len(x)
    noise, out = left[rng.integers(0, len(left), (count, n + 50))], np.zeros((count, n + 50))
    for t in range(order, n + 50):
        out[:, t] = (out[:, t - order:t][:, ::-1] * w).sum(1) + noise[:, t]
    return out[:, 50:]


def main() -> None:
    def options(p):
        p.add_argument("--rate", type=float, default=.02, help="忘れる速さ（0〜0.2）。小さいほど長い過去を基準にする")
        p.add_argument("--order", type=int, default=2, help="何時点前までの値で予測するか")
        p.add_argument("--smooth", type=int, help="点数をならす長さ。長いほど、一瞬の外れを無視する（省略すると15。短い系列では件数の8分の1）")

    study = Study(__doc__, "ChangeFinder（変化点検知）", options, series=True)
    x, label = study.line(least=60)
    a, n = study.args, len(x)
    a.smooth = a.smooth or min(15, n // 8)
    if not 0 < a.rate <= .2 or not 1 <= a.order <= 10 or not 2 <= a.smooth <= n // 5:
        ds.fail(f"--rate は0より大きく0.2以下、--order は1〜10、--smooth は2〜{n // 5}にしてください。")
    warm = min(n // 4, max(30, int(1 / a.rate)))  # 学び始めは点数が落ち着かないため、判定しない
    z = (x - np.median(x)) / (x.std() or 1)
    outlier, score = change_score(z, a.rate, a.order, a.smooth)
    null = change_score(quiet_copies(z, a.order, study.rng, 200), a.rate, a.order, a.smooth)[1]
    limit = float(np.quantile(null[:, warm:].max(1), .95))
    value, found, t = score[0], [], warm
    while t < n:
        if value[t] > limit:
            end = t
            while end + 1 < n and value[end + 1:end + 1 + a.smooth].max(initial=-np.inf) > limit:
                end += 1
            found.append((t, t + int(value[t:end + 1].argmax())))
            t = end + a.smooth
        t += 1
    changes = []
    for start, top in found:
        # 点数は少し遅れて上がるので、前後を別々の正規分布とみなしたとき、最もよく分かれる時点を、始まりとみなす
        low = max(changes[-1]["index"] if changes else 0, start - 4 * a.smooth)
        high = min(n, top + 2 * a.smooth)
        span = range(low + 5, high - 5)
        cost = [(c - low) * np.log(z[low:c].var() + 1e-9) + (high - c) * np.log(z[c:high].var() + 1e-9) for c in span]
        c = span[int(np.argmin(cost))] if cost else top
        before, after = x[max(0, c - 30):c], x[c:c + 30]
        changes.append({"index": c, "label": label[c], "detected": label[start], "before": float(before.mean()), "after": float(after.mean()),
                        "sd_before": float(before.std()), "sd_after": float(after.std()), "score": float(value[top])})

    fig, axes = study.plt.subplots(2, 1, figsize=(9, 5.4), sharex=True)
    axes[0].plot(x, color=ds.BLUE, lw=1.2)
    axes[0].set_title(study.name, loc="left", fontsize=11)
    axes[1].plot(np.arange(warm, n), value[warm:], color=ds.ORANGE, lw=1.6)
    axes[1].axhline(limit, color=ds.SUB, ls="--", lw=1.2)
    axes[1].set_title("変化点の点数（破線を超えると変化とみなす）", loc="left", fontsize=11)
    for ax in axes:
        ax.axvspan(0, warm, color="#f0f0f0", lw=0)
        for c in changes:
            ax.axvline(c["index"], color=ds.INK, lw=1.2)
    ticks = np.linspace(0, n - 1, 6).astype(int)
    axes[1].set_xticks(ticks, [label[i] for i in ticks])
    fig.tight_layout()
    study.report.figure(fig, "change.png", "見つかった変化点", "黒い縦線が変化点です。左の灰色の部分は、ふだんの動きを学んでいる期間なので判定しません。")
    if changes:
        study.report.heading("変化の前後")
        study.report.table(["変化した時点", "点数が境目を超えた時点", "直前30時点の平均", "直後30時点の平均", "直前の標準偏差", "直後の標準偏差"],
                           [[c["label"], c["detected"], *(f"{c[k]:.4g}" for k in ("before", "after", "sd_before", "sd_after"))] for c in changes])
    import pandas as pd
    pd.DataFrame({"時点": label, "値": x, "外れ値の点数": outlier[0], "変化点の点数": value}).to_csv(study.out / "scores.csv", index=False, encoding="utf-8-sig")
    lines = [f"{c['label']}: 平均 {c['before']:.4g} → {c['after']:.4g}、標準偏差 {c['sd_before']:.3g} → {c['sd_after']:.3g}（{c['detected']} の時点で検知）" for c in changes[:8]]
    verdict = f"動き方が変わった時点が{len(changes)}か所見つかりました。" if changes else "動き方の変化は見つかりませんでした。"
    study.notes.append(f"最初の{warm}時点は学習に使うため、判定していません。境目は、変化のない系列でも20回に1回は超える高さです。")
    from stats_tools import find_period
    m = find_period(x)
    if m:
        study.notes.append(f"{m}時点ごとの周期があります。先に stl で季節を除いた値（stl.csv の「季節を除いた値」）を使うと、見落としと誤検知が減ります。")
    study.finish(verdict, lines, changes=changes, limit=limit, warm_up=warm)


if __name__ == "__main__":
    main()
