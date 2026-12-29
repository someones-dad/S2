"""Transformerに、入力の文字列を出力の文字列へ変換する規則を、例から学ばせる。

例: python train.py dates.csv --source 元の表記 --target 標準の表記 --out results
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ds_common as ds  # noqa: E402
import evaluation as ev  # noqa: E402
import model as tf  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MAX_LEN = 200


def text(value) -> str:
    """数値として読まれた列も、見た目どおりの文字列に戻す（3.0 → 3）。"""
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value).strip()


def read_pairs(args, notes):
    df, _, _ = ds.load_any(args.data, args.sheet)
    if df is None:
        ds.fail("入力と出力の列がある表（CSVやExcelなど）を渡してください。")
    for name in (args.source, args.target):
        if name not in df:
            ds.fail(f"列 '{name}' がありません。列: {', '.join(map(str, df.columns))}")
    if args.source == args.target:
        ds.fail("--source と --target には、別の列を指定してください。")
    rows = df[[args.source, args.target]].dropna()
    if len(rows) < len(df):
        notes.append(f"空欄のある{len(df) - len(rows)}行を除きました。")
    pairs = pd.DataFrame({"source": rows[args.source].map(text), "target": rows[args.target].map(text)})
    pairs = pairs[(pairs.source != "") & (pairs.target != "")].drop_duplicates()
    clash = pairs.duplicated("source", keep=False).sum()
    if clash:
        notes.append(f"同じ入力に違う出力が付いた行が{clash}行あります。どれかは必ず外れるので、データを確かめてください。")
    count = [pairs[c].map(lambda s: len(tf.Tokenizer.cut(args.unit, s))) for c in ("source", "target")]
    long = (count[0] > args.max_len) | (count[1] > args.max_len)
    if long.any():
        notes.append(f"{args.max_len}トークンを超える{long.sum()}行を除きました（--max-len で変更）。")
    pairs = pairs[~long].reset_index(drop=True)
    if len(pairs) < 200:
        ds.fail(f"使える組が{len(pairs)}件しかありません。重複を除いて200件以上、できれば数千件が必要です。")
    return pairs


def split(pairs, seed):
    """同じ入力が、学習とテストにまたがらないように分ける（80 / 10 / 10）。"""
    inputs = pairs.source.unique()
    order = np.random.default_rng(seed).permutation(len(inputs))
    place = dict(zip(inputs[order], np.arange(len(inputs)) / len(inputs)))
    at = pairs.source.map(place).to_numpy()
    return [np.flatnonzero(m) for m in (at < .8, (at >= .8) & (at < .9), at >= .9)]


def batches(ids, index, size, rng):
    """長さの近い組をまとめ、穴埋めを減らす（論文 5.1）。"""
    order = rng.permutation(index)
    for start in range(0, len(order), size * 20):
        block = sorted(order[start:start + size * 20], key=lambda i: len(ids[i][0]) + len(ids[i][1]))
        chunks = [block[i:i + size] for i in range(0, len(block), size)]
        for k in rng.permutation(len(chunks)):
            yield tf.pad([ids[i][0] for i in chunks[k]]), tf.pad([ids[i][1] for i in chunks[k]])


def valid_loss(model, ids, index):
    total = count = 0
    order = sorted(index, key=lambda i: len(ids[i][0]))
    for s in range(0, len(order), 128):
        part = order[s:s + 128]
        target = tf.pad([ids[i][1] for i in part])
        n = int((target[:, 1:] != tf.PAD).sum())
        total += model.loss(tf.pad([ids[i][0] for i in part]), target)[0].data * n
        count += n
    return total / count


def fit(model, ids, train, valid, args, watch=None):
    """学習する。検証の誤差が下がらなくなるか、歩数か時間の上限で止める。"""
    adam = tf.Adam(model.p, model.config["d_model"], args.warmup, args.lr_factor)
    rng, began = np.random.default_rng(args.seed), time.time()
    history, recent, best, best_loss, bad, reason, running = [], [], None, np.inf, 0, "歩数の上限", []
    while reason == "歩数の上限" and adam.t < args.steps:
        for source, target in batches(ids, train, args.batch, rng):
            running.append(model.train_step(source, target, args.smoothing))
            adam.step()
            if watch:
                watch(adam.t, model)
            if not np.isfinite(running[-1]):
                ds.fail("学習が発散しました。--lr-factor 0.5 のように、学習率を下げてください。")
            if adam.t % args.check == 0 or adam.t == args.steps:
                now = valid_loss(model, ids, valid)
                history.append((adam.t, float(np.mean(running)), float(now), adam.rate(adam.t)))
                running = []
                recent = [*recent[-4:], {k: t.data for k, t in model.p.items()}]
                if now < best_loss - 1e-4:
                    best, best_loss, bad = recent[-1], now, 0
                else:
                    bad += 1
                if bad >= args.patience:
                    reason = "検証の誤差が下がらなくなった"
                    break
                if time.time() - began > args.seconds:
                    reason = "時間の上限"
                    break
            if adam.t >= args.steps:
                break
    # 論文 6.1 と同じく、最後の5回分の重みを平均したものも候補にし、検証の誤差が小さいほうを使う
    for k in model.p:
        model.p[k].data = np.mean([w[k] for w in recent], 0)
    if valid_loss(model, ids, valid) > best_loss:
        for k in model.p:
            model.p[k].data = best[k]
    return history, reason, time.time() - began


def translate_all(model, tokenizer, sources, max_len, beam, alpha=0.6):
    """長さの近い入力をまとめて変換し、元の順に戻す。"""
    ids = [tokenizer.encode(s) + [tf.EOS] for s in sources]
    out = [None] * len(ids)
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    for s in range(0, len(order), 64):
        part = order[s:s + 64]
        for i, (tokens, sure) in zip(part, model.translate(tf.pad([ids[i] for i in part]), max_len, beam, alpha)):
            out[i] = (tokenizer.decode(tokens), sure)
    return out


def edit_distance(a, b) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def nearest(train, test):
    """単純な基準: 見た目が最も近い学習データの出力を、そのまま答える。"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), lowercase=False)
    known = vec.fit_transform(train.source)
    pick = [int(np.asarray((known @ row.T).todense()).argmax()) for row in vec.transform(test.source)]
    return train.target.to_numpy()[pick]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data")
    parser.add_argument("--source", required=True, help="入力の列名")
    parser.add_argument("--target", required=True, help="出力の列名")
    parser.add_argument("--out", default="results")
    parser.add_argument("--sheet", help="Excelのシート名")
    parser.add_argument("--unit", choices=["char", "word"], default="char", help="トークンの単位。word は空白で区切る")
    parser.add_argument("--d-model", type=int, default=64, help="ベクトルの長さ（論文は512）")
    parser.add_argument("--heads", type=int, default=4, help="ヘッドの数（論文は8）")
    parser.add_argument("--layers", type=int, default=2, help="エンコーダーとデコーダーの層の数（論文は6）")
    parser.add_argument("--d-ff", type=int, help="全結合層の中間の長さ（省略時は d-model の4倍。論文も4倍）")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--smoothing", type=float, default=0.1, help="ラベル平滑化")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--steps", type=int, default=6000, help="重みを直す回数の上限（論文は10万）")
    parser.add_argument("--warmup", type=int, default=600, help="学習率を上げる歩数（論文は4000）")
    parser.add_argument("--lr-factor", type=float, default=1.0, help="学習率全体に掛ける数（論文は1）")
    parser.add_argument("--check", type=int, default=100, help="検証する間隔（歩）")
    parser.add_argument("--patience", type=int, default=8, help="検証が何回続けて良くならなければ止めるか")
    parser.add_argument("--seconds", type=float, default=300, help="学習時間の上限")
    parser.add_argument("--beam", type=int, default=4, help="ビームサーチの幅（論文は4）")
    parser.add_argument("--max-len", type=int, default=MAX_LEN, help="扱う長さの上限（トークン数）")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.d_ff = args.d_ff or args.d_model * 4
    if args.d_model % args.heads or args.d_model % 2:
        ds.fail("--d-model は、偶数で、--heads で割り切れる数にしてください。")

    notes: list[str] = []
    pairs = read_pairs(args, notes)
    parts = split(pairs, args.seed)
    train, valid, test = (pairs.iloc[i] for i in parts)
    if len(train) < 1000:
        notes.append(f"学習に使えるのは{len(train)}件です。Transformerには少なめで、規則を覚えきれないことがあります。")
    tokenizer = tf.Tokenizer.fit(args.unit, [*train.source, *train.target])
    ids = [(tokenizer.encode(s) + [tf.EOS], [tf.BOS] + tokenizer.encode(t) + [tf.EOS]) for s, t in zip(pairs.source, pairs.target)]
    model = tf.Transformer(len(tokenizer.tokens), args.d_model, args.heads, args.layers, args.d_ff, args.dropout, args.seed)
    model.top = 1 - args.smoothing + args.smoothing / len(tokenizer.tokens)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"学習{len(train)}件 / 検証{len(valid)}件 / テスト{len(test)}件、トークン{len(tokenizer.tokens)}種類、重み{model.size():,}個", flush=True)
    history, reason, spent = fit(model, ids, parts[0], parts[1], args)
    if reason != "検証の誤差が下がらなくなった":
        notes.append(f"{reason}で学習を止めました。--steps や --seconds を増やすと、良くなる余地があります。")
    max_out = min(args.max_len, max(len(ids[i][1]) for i in parts[0]) + 10)
    tf.save(out / "model.npz", model, tokenizer, {"max_out": max_out, "source": args.source, "target": args.target, "beam": args.beam})

    shown = test.iloc[:2000]  # 件数が多いときは、時間を抑える
    if len(shown) < len(test):
        notes.append(f"テストは{len(test)}件のうち{len(shown)}件で評価しました。")
    result = translate_all(model, tokenizer, list(shown.source), max_out, args.beam)
    answers = shown.target.map(lambda s: tokenizer.unit == "word" and " ".join(s.split()) or s).to_numpy()
    pred, sure = np.array([r[0] for r in result], object), np.array([r[1] for r in result])
    right = pred == answers
    rng = np.random.default_rng(args.seed)
    low, high = np.percentile([right[rng.integers(0, len(right), len(right))].mean() for _ in range(1000)], [2.5, 97.5])
    if right.all():  # 全問正解では引き直しても幅が出ないので、「3の法則」で下限を示す
        low = max(0.0, 1 - 3 / len(right))
    errors = float(sum(map(edit_distance, answers, pred)) / sum(map(len, answers)))
    near = float((nearest(train, shown) == answers).mean())
    copy = float((shown.source.to_numpy() == answers).mean())
    common = float((answers == train.target.mode()[0]).mean())
    base = {"見た目が最も近い学習データの答え": near, "入力をそのまま返す": copy, "最も多い答えをいつも返す": common}
    top, best = max(base.items(), key=lambda kv: kv[1])
    rate = float(right.mean())
    better = low > best
    verdict = (f"テスト{len(right)}件のうち{rate:.1%}で、出力が正解と完全に一致しました。単純な基準（{top}、{best:.1%}）"
               + ("より良く、変換の規則をとらえています。" if better else "を超えたとは言えません。この手法を使う根拠は弱いです。"))
    unknown = sum(tf.UNK in ids[i][0] for i in parts[2])
    if unknown:
        notes.append(f"テストの{unknown}件に、学習データにない{'文字' if args.unit == 'char' else '語'}が入っていました。その部分は区別できません。")
    notes.append("入力の書き方が学習データと違うと、もっともらしい誤った出力を返します。新しい書き方が増えたら、例を足して学習し直してください。")

    table = pd.DataFrame({args.source: shown.source.to_numpy(), "正解": answers, "予測": pred, "確信度": sure.round(4), "一致": right})
    table.to_csv(out / "test_predictions.csv", index=False, encoding="utf-8-sig")
    metrics = {"verdict": verdict, "exact_match": rate, "interval": [float(low), float(high)], "character_error_rate": errors, "baselines": base,
               "steps": history[-1][0], "seconds": round(spent, 1), "stopped": reason, "parameters": model.size(), "notes": notes, "history": history}
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")

    print("判定:", verdict)
    print(f"  完全一致率: {rate:.4g}（95%区間 {low:.4g}〜{high:.4g}）")
    print(f"  文字の誤り率: {errors:.4g}（正解の文字数に対する、直す必要のある文字数）")
    for name, value in base.items():
        print(f"  基準: {name} {value:.4g}")
    wrong = table[~table["一致"]].sort_values("確信度", ascending=False)
    sureness = [[name, f"{at.sum()}件", f"{right[at].mean():.1%}" if at.any() else "-"] for name, at in (("0.9以上", sure >= .9), ("0.9未満", sure < .9))]
    if len(wrong):
        print("  確信度" + " / ".join(f"{name}: {n}中{ok}が一致" for name, n, ok in sureness))
        print("間違いの例:")
        for _, r in wrong.head(3).iterrows():
            print(f"  {r[args.source][:40]} → {r['予測'][:40]}（正解 {r['正解'][:40]}、確信度 {r['確信度']:.2f}）")
    print(f"学習: {history[-1][0]:,}歩、{spent:.0f}秒（{reason}で終了）")
    for note in notes:
        print("注意:", note)

    meta = {"source": Path(args.data).name, "target": args.target, "classes": None, "task": "sequence", "warnings": [],
            "summary": f"{args.source} → {args.target}、{len(pairs)}組"}
    report = ev.Report(out, "Transformer 解析結果", meta)
    report.heading("テストデータでの精度", f"学習{len(train)}件、検証{len(valid)}件、テスト{len(shown)}件。同じ入力は、学習とテストに分かれないようにしています。テストは学習に使っていません。")
    report.table(["方法", "完全一致率"], [["Transformer", f"{rate:.1%}（95%区間 {low:.1%}〜{high:.1%}）"], *([f"基準: {k}", f"{v:.1%}"] for k, v in base.items())])
    report.table(["モデルの確信度", "件数", "完全一致率"], sureness)
    draw_history(report, history)
    draw_attention(report, model, tokenizer, shown.source.iloc[0], max_out)
    report.heading("間違えた例", "確信度の高い順です。似た間違いが並んでいれば、その書き方の例を増やします。" if len(wrong) else "テストデータでは、間違いがありませんでした。")
    if len(wrong):
        report.table(["入力", "正解", "予測", "確信度"], wrong.head(20).iloc[:, :4].values.tolist())
    report.heading("正しく変換できた例")
    report.table(["入力", "予測", "確信度"], table[table["一致"]].head(10)[[args.source, "予測", "確信度"]].values.tolist())
    report.write(verdict, notes, {k: v for k, v in vars(args).items() if v is not None})


def draw_history(report, history) -> None:
    step, train, valid, _ = map(np.array, zip(*history))
    fig, ax = report.plt.subplots(figsize=(8, 3.6))
    ax.plot(step, train, color="#a8a8a8", lw=2, label="学習（平滑化の分だけ高く出る）")
    ax.plot(step, valid, color=ds.BLUE, lw=2, label="検証")
    ax.set(xlabel="重みを直した回数（歩）", ylabel="誤差")
    ax.set_ylim(0)
    ax.legend(frameon=False)
    report.figure(fig, "history.png", "学習の進み方", "検証の線が下がりきって横ばいなら、十分に学習しています。検証だけが上がっていくなら、学習データを丸暗記しています。")


def draw_attention(report, model, tokenizer, source, max_out) -> None:
    ids = tf.pad([tokenizer.encode(source) + [tf.EOS]])
    tokens, _ = model.translate(ids, max_out, 1)[0]
    memory, hide = model.encode(ids)
    model.decode(np.array([[tf.BOS, *tokens]]), memory, hide)
    weight = model.seen[f"decoder.{model.config['layers'] - 1}.cross"][0].mean(0)[:40, :60]
    names = [*tokenizer.cut(tokenizer.unit, source), "終わり"][:60]
    outs = [*(tokenizer.tokens[t] for t in tokens), "終わり"][:40]
    fig, ax = report.plt.subplots(figsize=(min(12, 2 + .38 * len(names)), min(12, 1.4 + .32 * len(outs))))
    from matplotlib.colors import LinearSegmentedColormap
    ax.imshow(weight, cmap=LinearSegmentedColormap.from_list("b", ["#ffffff", ds.PALE, ds.BLUE, "#0d3f80"]), vmin=0, aspect="auto")
    ax.set_xticks(range(len(names)), names, rotation=90 if tokenizer.unit == "word" else 0)
    ax.set_yticks(range(len(outs)), outs)
    ax.set(xlabel="入力", ylabel="出力")
    ax.grid(False)
    report.figure(fig, "attention.png", "出力の各文字が、入力のどこを見たか", "テストの1件目の例です。色が濃いほど、強く見ています（最後の層の、全ヘッドの平均）。手がかりであり、判断の理由そのものではありません。")


if __name__ == "__main__":
    main()
