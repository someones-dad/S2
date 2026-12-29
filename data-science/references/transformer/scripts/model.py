"""論文 "Attention Is All You Need"（Vaswani ほか, 2017）の基本的なTransformerを、NumPyだけで書いたもの。

構造は論文に合わせている: エンコーダーとデコーダー、縮小付き内積注意、マルチヘッド、正弦波の位置情報、
残差接続のあとの層正規化、ReLUの全結合層、埋め込みと出力層の重みの共有。大きさだけを小さくしてある。
学習に必要な微分も、演算ごとに書いてある（TAPE に逆向きの計算を積み、backward で逆順に実行する）。
"""
from __future__ import annotations

import numpy as np

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]
TAPE: list | None = None  # 学習中だけリストになる


class Tensor:
    __slots__ = ("data", "grad")

    def __init__(self, data):
        self.data, self.grad = data, None

    def add(self, g):
        self.grad = g if self.grad is None else self.grad + g


def record(out, back):
    if TAPE is not None:
        TAPE.append((out, back))
    return out


# ---- 演算。それぞれ、順方向の計算と、微分を戻す計算の組 ----

def linear(x, w, b=None):
    """x W + b"""
    out = Tensor(x.data @ w.data + (0 if b is None else b.data))

    def back(g):
        w.add(x.data.reshape(-1, x.data.shape[-1]).T @ g.reshape(-1, g.shape[-1]))
        if b is not None:
            b.add(g.reshape(-1, g.shape[-1]).sum(0))
        x.add(g @ w.data.T)
    return record(out, back)


def output_scores(x, table):
    """埋め込み表をそのまま使い、各トークンの点数を出す（論文 3.4 の重み共有）。"""
    out = Tensor(x.data @ table.data.T)

    def back(g):
        table.add(g.reshape(-1, g.shape[-1]).T @ x.data.reshape(-1, x.data.shape[-1]))
        x.add(g @ table.data)
    return record(out, back)


def add(a, b):
    out = Tensor(a.data + b.data)

    def back(g):
        a.add(g)
        b.add(g)
    return record(out, back)


def relu(x):
    keep = x.data > 0
    return record(Tensor(x.data * keep), lambda g: x.add(g * keep))


def dropout(x, rate, rng):
    if TAPE is None or rate <= 0:
        return x
    keep = (rng.random(x.data.shape, dtype=np.float32) >= rate).astype(x.data.dtype) / (1 - rate)
    return record(Tensor(x.data * keep), lambda g: x.add(g * keep))


def embed(table, ids):
    """番号に対応する行を取り出し、√d_model 倍する（論文 3.4）。"""
    scale = float(np.sqrt(table.data.shape[1]))
    out = Tensor(table.data[ids] * scale)

    def back(g):
        full = np.zeros_like(table.data)
        np.add.at(full, ids.ravel(), g.reshape(-1, g.shape[-1]) * scale)
        table.add(full)
    return record(out, back)


def layer_norm(x, gain, bias, eps=1e-5):
    mean = x.data.mean(-1, keepdims=True)
    std = np.sqrt(x.data.var(-1, keepdims=True) + eps)
    z = (x.data - mean) / std
    out = Tensor(z * gain.data + bias.data)

    def back(g):
        gain.add((g * z).reshape(-1, z.shape[-1]).sum(0))
        bias.add(g.reshape(-1, g.shape[-1]).sum(0))
        g = g * gain.data
        x.add((g - g.mean(-1, keepdims=True) - z * (g * z).mean(-1, keepdims=True)) / std)
    return record(out, back)


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def split_heads(x, h):
    b, n, d = x.data.shape
    out = Tensor(x.data.reshape(b, n, h, d // h).transpose(0, 2, 1, 3))
    return record(out, lambda g: x.add(g.transpose(0, 2, 1, 3).reshape(b, n, d)))


def merge_heads(x):
    b, h, n, d = x.data.shape
    out = Tensor(x.data.transpose(0, 2, 1, 3).reshape(b, n, h * d))
    return record(out, lambda g: x.add(g.reshape(b, n, h, d).transpose(0, 2, 1, 3)))


def attention(q, k, v, hide):
    """Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V（論文の式1）。hide が True の場所は見えない。"""
    scale = 1 / float(np.sqrt(q.data.shape[-1]))
    score = q.data @ k.data.swapaxes(-1, -2) * scale
    weight = softmax(np.where(hide, np.float32(-1e9), score))
    out = Tensor(weight @ v.data)

    def back(g):
        v.add(weight.swapaxes(-1, -2) @ g)
        gw = g @ v.data.swapaxes(-1, -2)
        gs = weight * (gw - (gw * weight).sum(-1, keepdims=True)) * scale
        q.add(gs @ k.data)
        k.add(gs.swapaxes(-1, -2) @ q.data)
    return record(out, back), weight


def smoothed_loss(scores, target, smoothing):
    """ラベル平滑化つきの交差エントロピー。穴埋めの <pad> は数えない。"""
    p = softmax(scores.data)
    size, keep = p.shape[-1], target != PAD
    count = max(1, int(keep.sum()))
    want = np.full_like(p, smoothing / size)
    np.put_along_axis(want, target[..., None], 1 - smoothing + smoothing / size, -1)
    log_p = np.log(p + 1e-12)
    loss = float(-((want * log_p).sum(-1) * keep).sum() / count)
    return record(Tensor(loss), lambda g: scores.add((p - want) * keep[..., None] / count * g)), log_p


def backward(loss, tape):
    loss.grad = np.float32(1)
    for out, back in reversed(tape):
        if out.grad is not None:
            back(out.grad)
            out.grad = None


def positional_encoding(length, d):
    """PE(pos, 2i) = sin(pos / 10000^(2i/d))、PE(pos, 2i+1) = cos(同じ角度)"""
    angle = np.arange(length)[:, None] / 10000 ** (np.arange(0, d, 2) / d)
    table = np.zeros((length, d), np.float32)
    table[:, 0::2], table[:, 1::2] = np.sin(angle), np.cos(angle)
    return table


# ---- モデル本体 ----

class Transformer:
    def __init__(self, vocab, d_model=64, heads=4, layers=2, d_ff=256, dropout=0.1, seed=0, dtype=np.float32):
        self.config = dict(vocab=vocab, d_model=d_model, heads=heads, layers=layers, d_ff=d_ff, dropout=dropout)
        self.rng = np.random.default_rng(seed)
        self.dtype, self.p, self.seen = dtype, {}, {}
        self.top = 1.0  # ラベル平滑化をして学習したときの、確率の事実上の上限（確信度の補正に使う）
        self.p["embedding"] = Tensor(self.rng.normal(0, d_model ** -0.5, (vocab, d_model)).astype(dtype))
        for side, blocks in (("encoder", ("self",)), ("decoder", ("self", "cross"))):
            for n in range(layers):
                at = f"{side}.{n}"
                for block in blocks:
                    for name in "QKVO":
                        self._matrix(f"{at}.{block}.{name}", d_model, d_model)
                self._matrix(f"{at}.ffn.W1", d_model, d_ff)
                self._matrix(f"{at}.ffn.W2", d_ff, d_model)
                self._vector(f"{at}.ffn.b1", d_ff, 0)
                self._vector(f"{at}.ffn.b2", d_model, 0)
                for block in (*blocks, "ffn"):
                    self._vector(f"{at}.{block}.gain", d_model, 1)
                    self._vector(f"{at}.{block}.bias", d_model, 0)

    def _matrix(self, name, a, b):
        limit = np.sqrt(6 / (a + b))
        self.p[name] = Tensor(self.rng.uniform(-limit, limit, (a, b)).astype(self.dtype))

    def _vector(self, name, n, value):
        self.p[name] = Tensor(np.full(n, value, self.dtype))

    def size(self) -> int:
        return sum(t.data.size for t in self.p.values())

    def multi_head(self, at, x, memory, hide):
        h = self.config["heads"]
        q, k, v = (split_heads(linear(src, self.p[f"{at}.{name}"]), h) for name, src in (("Q", x), ("K", memory), ("V", memory)))
        out, self.seen[at] = attention(q, k, v, hide)
        return linear(merge_heads(out), self.p[f"{at}.O"])

    def feed_forward(self, at, x):
        inner = relu(linear(x, self.p[f"{at}.W1"], self.p[f"{at}.b1"]))
        return linear(inner, self.p[f"{at}.W2"], self.p[f"{at}.b2"])

    def add_norm(self, at, x, y):
        """LayerNorm(x + Dropout(Sublayer(x)))。論文と同じく、足したあとに正規化する。"""
        return layer_norm(add(x, dropout(y, self.config["dropout"], self.rng)), self.p[f"{at}.gain"], self.p[f"{at}.bias"])

    def enter(self, ids):
        x = embed(self.p["embedding"], ids)
        place = Tensor(positional_encoding(ids.shape[1], self.config["d_model"]).astype(self.dtype)[None])
        return dropout(add_constant(x, place.data), self.config["dropout"], self.rng)

    def encode(self, source):
        hide = (source == PAD)[:, None, None, :]
        x = self.enter(source)
        for n in range(self.config["layers"]):
            at = f"encoder.{n}"
            x = self.add_norm(f"{at}.self", x, self.multi_head(f"{at}.self", x, x, hide))
            x = self.add_norm(f"{at}.ffn", x, self.feed_forward(f"{at}.ffn", x))
        return x, hide

    def decode(self, target, memory, hide_source):
        n = target.shape[1]
        hide = np.triu(np.ones((n, n), bool), 1)[None, None] | (target == PAD)[:, None, None, :]
        x = self.enter(target)
        for i in range(self.config["layers"]):
            at = f"decoder.{i}"
            x = self.add_norm(f"{at}.self", x, self.multi_head(f"{at}.self", x, x, hide))
            x = self.add_norm(f"{at}.cross", x, self.multi_head(f"{at}.cross", x, memory, hide_source))
            x = self.add_norm(f"{at}.ffn", x, self.feed_forward(f"{at}.ffn", x))
        return output_scores(x, self.p["embedding"])

    def loss(self, source, target, smoothing=0.0):
        """正解を1つずらして入れ、次のトークンを当てる（教師強制）。"""
        memory, hide = self.encode(source)
        return smoothed_loss(self.decode(target[:, :-1], memory, hide), target[:, 1:], smoothing)

    def train_step(self, source, target, smoothing):
        global TAPE
        TAPE = []
        try:
            for t in self.p.values():
                t.grad = None
            loss, _ = self.loss(source, target, smoothing)
            backward(loss, TAPE)
        finally:
            TAPE = None
        return loss.data

    def translate(self, source, max_len, beam=4, alpha=0.6):
        """ビームサーチ。候補を beam 本残しながら1トークンずつ伸ばす。(トークン列, 確信度) のリストを返す。

        点数は log P / ((5 + 長さ) / 6)^alpha。確信度は、出力全体の確率（各トークンの確率の積）を、
        ラベル平滑化で下がる分だけ補正したもの。
        """
        rows = len(source)
        memory, hide = self.encode(source)
        memory = Tensor(np.repeat(memory.data, beam, 0))
        hide = np.repeat(hide, beam, 0)
        ids = np.full((rows * beam, 1), BOS)
        total = np.full((rows, beam), -np.inf)
        total[:, 0] = 0  # 最初は候補が1本だけ
        done = [[] for _ in range(rows)]
        for step in range(1, max_len + 1):
            scores = self.decode(ids, memory, hide).data[:, -1].astype(np.float64)
            scores[:, [PAD, BOS, UNK]] = -1e9
            log_p = np.log(softmax(scores) + 1e-300).reshape(rows, beam, -1) + total[..., None]
            size = log_p.shape[-1]
            best = np.argsort(-log_p.reshape(rows, -1), 1)[:, :2 * beam]
            chosen = np.zeros((rows, beam), int)
            token = np.zeros((rows, beam), int)
            penalty = ((5 + step) / 6) ** alpha
            for r in range(rows):
                slot = 0
                for c in best[r]:
                    value, b, t = log_p[r, c // size, c % size], c // size, c % size
                    if t == EOS or (step == max_len and np.isfinite(value)):
                        done[r].append((value / penalty, value, [*ids[r * beam + b, 1:], *([] if t == EOS else [t])]))
                    elif slot < beam:
                        chosen[r, slot], token[r, slot], total[r, slot] = r * beam + b, t, value
                        slot += 1
                total[r, slot:] = -np.inf
                # 終わった候補が、伸ばし中の候補の届きうる最高点より良ければ、その行は終わり
                if done[r] and max(done[r])[0] >= total[r].max() / ((5 + max_len) / 6) ** alpha:
                    total[r] = -np.inf
            if not np.isfinite(total).any():
                break
            ids = np.concatenate([ids[chosen.ravel()], token.reshape(-1, 1)], 1)
        best = [max(d, key=lambda item: item[0]) for d in done]
        # 確率は「終わり」の印の分も掛かっているので、トークン数に1を足して補正する
        return [([int(t) for t in tokens], float(min(1.0, np.exp(value - (len(tokens) + 1) * np.log(self.top))))) for _, value, tokens in best]


def add_constant(x, constant):
    return record(Tensor(x.data + constant), x.add)


class Adam:
    """論文 5.3 の設定。学習率は、はじめに上げて、そのあと 1/√step で下げる。"""

    def __init__(self, params, d_model, warmup, factor=1.0):
        self.params, self.d, self.warmup, self.factor, self.t = params, d_model, warmup, factor, 0
        self.m = {k: np.zeros_like(t.data) for k, t in params.items()}
        self.v = {k: np.zeros_like(t.data) for k, t in params.items()}

    def rate(self, step):
        return self.factor * self.d ** -0.5 * min(step ** -0.5, step * self.warmup ** -1.5)

    def step(self):
        self.t += 1
        lr = self.rate(self.t)
        a, b = 1 - 0.9 ** self.t, 1 - 0.98 ** self.t
        for k, t in self.params.items():
            self.m[k] = 0.9 * self.m[k] + 0.1 * t.grad
            self.v[k] = 0.98 * self.v[k] + 0.02 * t.grad ** 2
            t.data = t.data - (lr * (self.m[k] / a) / (np.sqrt(self.v[k] / b) + 1e-9)).astype(t.data.dtype)


# ---- 文字列とトークン番号の変換 ----

class Tokenizer:
    def __init__(self, unit, tokens):
        self.unit, self.tokens = unit, tokens
        self.index = {t: i for i, t in enumerate(tokens)}

    @classmethod
    def fit(cls, unit, texts):
        seen = {}
        for text in texts:
            for t in cls.cut(unit, text):
                seen[t] = seen.get(t, 0) + 1
        return cls(unit, SPECIAL + sorted(t for t in seen if t not in SPECIAL))

    @staticmethod
    def cut(unit, text):
        return list(text) if unit == "char" else text.split()

    def encode(self, text):
        return [self.index.get(t, UNK) for t in self.cut(self.unit, text)]

    def decode(self, ids):
        return ("" if self.unit == "char" else " ").join(self.tokens[i] for i in ids)


def pad(rows):
    out = np.full((len(rows), max(map(len, rows))), PAD)
    for i, row in enumerate(rows):
        out[i, :len(row)] = row
    return out


def save(path, model, tokenizer, extra):
    import json
    info = {"config": model.config, "top": model.top, "unit": tokenizer.unit, "tokens": tokenizer.tokens, **extra}
    np.savez_compressed(path, __info__=np.array(json.dumps(info, ensure_ascii=False)), **{k: t.data for k, t in model.p.items()})


def load(path):
    import json
    with np.load(path, allow_pickle=False) as data:
        info = json.loads(str(data["__info__"]))
        model = Transformer(**info["config"])
        model.top = info["top"]
        for k in model.p:
            model.p[k] = Tensor(data[k])
    return model, Tokenizer(info["unit"], info["tokens"]), info
