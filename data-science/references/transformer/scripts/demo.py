"""解説の動画と図で使う、小さなTransformerを学習する（1分ほど。結果は一時フォルダに残して使い回す）。"""
from __future__ import annotations

import json
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2] / "scripts"), str(HERE.parents[2] / "examples"), str(HERE)]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import make_sample_data  # noqa: E402
import model as tf  # noqa: E402
import train as tr  # noqa: E402

SOURCE, TARGET = "R5.3.4", "2023-03-04"
WATCH = [1, 100, 200, 400, 700, 1000, 2000, 3000]


def ids_of(tokenizer):
    return np.array([tokenizer.encode(SOURCE) + [tf.EOS]]), np.array([[tf.BOS] + tokenizer.encode(TARGET)])


def look(model, tokenizer):
    """例の入力と正解を入れ、注意の重みと、次の文字の確率を取り出す。"""
    source, target = ids_of(tokenizer)
    memory, hide = model.encode(source)
    scores = model.decode(target, memory, hide).data[0].copy()
    scores[:, [tf.PAD, tf.BOS, tf.UNK]] = -1e9
    return {k: v[0] for k, v in model.seen.items()}, tf.softmax(scores), memory.data[0]


def load():
    folder = Path(tempfile.gettempdir()) / "ds-transformer-demo"
    if not (folder / "watch.json").is_file():
        folder.mkdir(exist_ok=True)
        make_sample_data.write_dates(folder)
        df = pd.read_csv(folder / "dates.csv", dtype=str)
        pairs = pd.DataFrame({"source": df["元の表記"], "target": df["標準の表記"]}).drop_duplicates().reset_index(drop=True)
        parts = tr.split(pairs, 0)
        tokenizer = tf.Tokenizer.fit("char", [*pairs.source.iloc[parts[0]], *pairs.target.iloc[parts[0]]])
        ids = [(tokenizer.encode(s) + [tf.EOS], [tf.BOS] + tokenizer.encode(t) + [tf.EOS]) for s, t in zip(pairs.source, pairs.target)]
        model = tf.Transformer(len(tokenizer.tokens))
        saved = []

        def watch(step, m):
            if step in WATCH:
                out = m.translate(ids_of(tokenizer)[0], 14, 1)[0][0]
                saved.append({"step": step, "out": tokenizer.decode(out), "cross": look(m, tokenizer)[0]["decoder.1.cross"].mean(0).tolist()})
        args = Namespace(warmup=600, lr_factor=1.0, seed=0, steps=6000, batch=64, smoothing=.1, check=100, patience=8, seconds=600)
        history, *_ = tr.fit(model, ids, parts[0], parts[1], args, watch)
        tf.save(folder / "model.npz", model, tokenizer, {})
        (folder / "watch.json").write_text(json.dumps({"saved": saved, "history": history}), encoding="utf-8")
    model, tokenizer, _ = tf.load(folder / "model.npz")
    return model, tokenizer, json.loads((folder / "watch.json").read_text(encoding="utf-8"))
