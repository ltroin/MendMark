"""Text features and missing-token probabilities for the Llama-3 decoder."""

import ctypes
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from histories import Network
from search import lib, decode

ROOT = Path(__file__).resolve().parent
V = 128000
K5 = 5
NT = 10
M2 = 30.0
_f, _d, _l, _i = (
    np.ctypeslib.ndpointer(v, flags="C") for v in (np.float32, np.float64, np.int64, np.int32)
)
lib.guess.argtypes = [
    ctypes.c_int,
    _l,
    ctypes.c_int,
    ctypes.c_int,
    _f,
    _l,
    _f,
    _f,
    _f,
    ctypes.c_float,
    ctypes.c_float,
    _l,
    _l,
    _d,
    _l,
    _l,
    _d,
    ctypes.c_int,
    _f,
    _i,
    _f,
    _f,
    _f,
    _f,
]
lib.guess.restype = None


STOP = set(
    "a about above after again against all am an and any are aren't as at be because been before being below between both but by can cannot could couldn't did didn't do does doesn't doing don't down during each few for from further had hadn't has hasn't have haven't having he her here hers herself him himself his how i if in into is isn't it it's its itself just me more most my myself no nor not now of off on once only or other our ours ourselves out over own same she should so some such than that the their theirs them themselves then there these they this those through to too under until up very was we were what when where which while who whom why will with would you your yours yourself yourselves also may might must shall upon since yet however therefore s t ll ve re d m".split()
)


def kind(s):
    """Type index of one decoded token string."""
    w = s.strip()
    if not w:
        return 8
    if not re.search("[A-Za-z0-9\\u00c0-\\uffff]", w):
        return 0
    if re.fullmatch("[\\d.,:/%$-]+", w):
        return 1
    if w.lower() in STOP:
        return 2
    if not s[0].isspace() and (not s.startswith("▁")):
        return 3
    if w[0].isupper():
        return 4
    n = len(w)
    return 5 if n <= 4 else 6 if n <= 7 else 7


class Types:
    def __init__(self, tok):
        self.tok, self.m = tok, {}

    def __call__(self, ids):
        for i in ids:
            if i not in self.m:
                t = self.tok.convert_ids_to_tokens(int(i)) or ""
                self.m[i] = kind(
                    t.replace("\u0120", " ").replace("\u2581", " ").replace("\u010a", "\n")
                )
        return np.array([self.m[i] for i in ids], int)


class Table:
    def __init__(s, path):
        z = np.load(path, allow_pickle=False)
        s.U = z["unigram"].astype(float)
        s.V = len(s.U)
        s.p1 = (s.U + 0.5) / (s.U.sum() + 0.5 * len(s.U))
        s.k, s.c = np.cumsum(z["spacing"], dtype=np.int64), z["frequency"].astype(float)
        z.close()
        a, s.b = s.k // s.V, (s.k % s.V).astype(np.int64)
        s.ra = np.searchsorted(a, np.arange(s.V + 2))
        o = np.argsort(s.b, kind="stable")
        s.oa, s.oc, s.rb = (
            a[o].astype(np.int64),
            s.c[o],
            np.searchsorted(s.b[o], np.arange(s.V + 2)),
        )
        s.Z = float((s.p1 / (s.U + M2)).sum())
        s.memo, s.col, s.tmp, s.iu = {}, {}, np.zeros(len(s.U)), 1 / (s.U + M2)
        s.drop = np.zeros(len(s.U), bool)
        s.drop[128000:] = True

    def pair(s, a, b):
        q = a * s.V + b
        i = np.minimum(np.searchsorted(s.k, q), len(s.k) - 1)
        return (np.where(s.k[i] == q, s.c[i], 0) + M2 * s.p1[b]) / (s.U[a] + M2)

    def column(s, r):
        """predecessors of r, their counts, and sum_j p1(j) P(r | j)."""
        if r not in s.col:
            i, j = s.rb[r], s.rb[r + 1]
            a, c = s.oa[i:j], s.oc[i:j]
            s.col[r] = (a, c, float((s.p1[a] * c / (s.U[a] + M2)).sum() + M2 * s.p1[r] * s.Z))
        return s.col[r]

    def best(s, l, r, K=5):
        """Return the most likely missing words, their weights and the normalizer."""
        q = s.memo.get((l, r))
        if q is None:
            i, j = s.ra[l], s.ra[l + 1]
            b, c = s.b[i:j], s.c[i:j]
            a, d, Q = s.column(r)
            s.tmp[a] = d
            hb = (s.tmp[b] + M2 * s.p1[r]) * s.iu[b]
            s.tmp[a] = 0
            tot = (float(c @ hb) + M2 * Q) * s.iu[l]
            f1 = (c + M2 * s.p1[b]) * s.iu[l]
            fa = (M2 * s.iu[l]) * s.p1[a]
            ha = (d + M2 * s.p1[r]) * s.iu[a]
            X = []
            for w, f, h in ((b, f1, hb), (a, fa, ha)):
                v = f * h
                n = min(K + 2, len(v))
                t = np.argpartition(v, len(v) - n)[len(v) - n :] if n else np.zeros(0, int)
                X.append((w[t], v[t], f[t], h[t]))
            w, v, f, h = (np.concatenate(x) for x in zip(*X))
            v = np.where(s.drop[w], 0, v)
            t = np.argsort(-v, kind="stable")
            _, u = np.unique(w[t], return_index=True)
            t = t[np.sort(u)][:K]
            q = s.memo[(l, r)] = (w[t], v[t] / tot, f[t], h[t], tot)
        return q


def gap_features(tb, toks):
    """Six features compare an intact pair with deletion, insertion and replacement."""
    n = len(toks)
    t = [int(v) for v in toks]
    o = np.zeros((n, 6), np.float32)
    for j in range(1, n):
        for k, r in ((0, j), (3, j + 1)):
            if r >= n:
                continue
            _, pi, _, _, g = tb.best(t[j - 1], t[r])
            a = float(tb.pair(np.array([t[j - 1]]), np.array([t[r]]))[0])
            u = float(tb.p1[t[r]])
            o[j, k : k + 3] = (
                np.log(a / g) if k == 0 else np.log(a / u),
                np.log(g / u),
                pi[0] if len(pi) else 0,
            )
    return o


def pad(v, k):
    o = np.full(len(v), np.nan)
    if k > 0:
        o[k:] = v[:-k]
    else:
        o[:k] = v[-k:]
    return o


class Public:
    """Token types, count estimates, distances to repeats and position."""

    def __init__(self, tb, tok):
        self.tok = tok
        self.TY = Types(tok)
        self.len = {}
        self.K, self.C, self.U, self.V = tb.k, tb.c, tb.U, tb.V
        self.pu = (tb.U + 0.5) / tb.U[:-1].sum()

    def bigram(self, a, b):
        k = a * self.V + b
        i = np.minimum(np.searchsorted(self.K, k), len(self.K) - 1)
        c = np.where(self.K[i] == k, self.C[i], 0.0)
        return np.log((c + 30 * self.pu[b]) / (self.U[a] + 30))

    def __call__(self, x):
        x = np.asarray(x, np.int64)
        ty = self.TY(x.tolist())
        lf = np.log(self.pu[x])
        for q in x.tolist():
            if q not in self.len:
                self.len[q] = float(len(self.tok.convert_ids_to_tokens(q) or ""))
        F = np.stack([ty, lf, np.array([self.len[q] for q in x.tolist()])], 1).astype(float)
        B = np.r_[np.nan, self.bigram(x[:-1], x[1:])]
        b0 = B - np.r_[np.nan, lf[1:]]
        return np.concatenate(
            [F]
            + [np.stack([pad(F[:, j], s) for j in range(3)], 1) for s in (1, -1, 2, -2)]
            + [np.stack([B, b0, pad(B, -1), pad(b0, -1)], 1)],
            1,
        )

    def repetition(self, v):
        v = np.asarray(v, np.int64)
        n = len(v)
        t = np.arange(1, n)
        a, b = v[t - 1], v[t]
        ty = np.asarray(self.TY(v.tolist()))
        lu = np.log(self.pu[v])
        last, cnt, rep, dist = {}, {}, np.zeros(n), np.full(n, 999.0)
        for j, q in enumerate(v.tolist()):
            rep[j] = cnt.get(q, 0)
            dist[j] = j - last[q] if q in last else 999
            cnt[q] = cnt.get(q, 0) + 1
            last[q] = j
            if q not in self.len:
                self.len[q] = float(len(self.tok.convert_ids_to_tokens(q) or ""))
        L = np.array([self.len[q] for q in v.tolist()])
        return np.stack(
            [
                self.bigram(a, b),
                lu[t],
                lu[t - 1],
                ty[t],
                ty[t - 1],
                L[t],
                L[t - 1],
                np.minimum(rep[t], 4),
                np.minimum(dist[t], 300),
                t,
                np.log(self.U[a] + 1),
                np.minimum(rep[t - 1], 4),
            ],
            1,
        )


def features(public, toks):
    """(n, d) public features from local context, repetition and position."""
    x = public(toks)
    n = len(toks)
    p = np.zeros((n, 12))
    p[1:] = public.repetition(np.asarray(toks, np.int64))
    ty = x[:, [0, 3, 6, 9, 12]]
    num = np.delete(x, [0, 3, 6, 9, 12], 1)
    o = [
        np.where(np.isnan(ty[:, [j]]), 0, ty[:, [j]] == np.arange(NT)[None]).astype(np.float32)
        for j in range(5)
    ]
    z = np.concatenate(
        [
            num,
            (
                np.isnan(num[:, [-4, -2, 4, 6, 8, 10]]).astype(float)
                if num.shape[1] > 10
                else num[:, :0]
            ),
            p[:, [0, 1, 2, 5, 6, 7, 10, 11]],
            np.log1p(p[:, [8]]),
            p[:, [9]] / 100,
            np.full((n, 1), n / 100),
        ],
        1,
    )
    return np.concatenate([np.nan_to_num(z).astype(np.float32)] + o, 1)


class EditEncoder:
    """ELECTRA with a two-output head aligned to the received tokens."""

    def __init__(s, model, tok):
        s.LT = tok
        s.tok = AutoTokenizer.from_pretrained(model)
        s.net = AutoModel.from_pretrained(model).float().eval()
        s.head = nn.Sequential(
            nn.Linear(3 * s.net.config.hidden_size + 1, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 2),
        ).eval()
        s.piece = {}
        s.dev = "cpu"
        # Store the change in each binary16 bit pattern modulo 2**16.
        # This reconstructs the fine-tuned parameters without a rounding step.
        digest = sha256()
        with np.load(ROOT / "edits.npz", allow_pickle=False) as changes, torch.no_grad():
            for name, tensor in sorted(s.net.state_dict().items()):
                base = tensor.numpy().astype("<f2").view("<u2")
                tuned = (base + changes[name]).view("<f2")
                digest.update(tuned.tobytes())
                tensor.copy_(torch.from_numpy(tuned))
            s.head.load_state_dict(
                {k: torch.from_numpy(changes["head." + k]) for k in s.head.state_dict()}
            )
        if (
            digest.hexdigest()
            != "59272cabc45d828f15f4b0ed3a4ccff58d37af75ef2a9c21f54183c42413f3a4"
        ):
            raise ValueError("ELECTRA base parameters do not match the edit encoder")

    def text(s, t):
        """Align each received token to a word piece by its starting character."""
        for v in t:
            if v not in s.piece:
                s.piece[v] = s.LT.decode([v])
        P = [s.piece[v] for v in t]
        st = np.cumsum([0] + [len(v) for v in P])
        e = s.tok("".join(P), return_offsets_mapping=True, truncation=True, max_length=512)
        o = np.array(e["offset_mapping"][1:-1])
        if not len(o):
            raise ValueError("Input contains no word pieces")
        q = np.searchsorted(
            o[:, 0], st[:-1] + np.array([len(v) - len(v.lstrip()) for v in P]), "left"
        )
        return e["input_ids"], np.clip(q, 0, len(o) - 1) + 1

    def batch(s, T):
        E = [s.text(t) for t in T]
        n = max(len(a) for a, _ in E)
        m = max(len(b) for _, b in E)
        ids, att, ix, ok = (
            np.full((len(E), n), s.tok.pad_token_id),
            np.zeros((len(E), n), int),
            np.zeros((len(E), m), int),
            np.zeros((len(E), m), bool),
        )
        for i, (a, b) in enumerate(E):
            ids[i, : len(a)] = a
            att[i, : len(a)] = 1
            ix[i, : len(b)] = b
            ok[i, : len(b)] = True
        return [torch.tensor(v, device=s.dev) for v in (ids, att, ix, ok)]

    def __call__(s, T):
        ids, att, ix, ok = s.batch(T)
        h = s.net(input_ids=ids, attention_mask=att).last_hidden_state
        g = h.gather(1, ix[:, :, None].expand(-1, -1, h.shape[2]))
        z = torch.zeros_like(g[:, :1])
        same = torch.cat([torch.zeros_like(ix[:, :1]), (ix[:, 1:] == ix[:, :-1]).long()], 1)[
            :, :, None
        ].to(g.dtype)
        return (
            s.head(
                torch.cat([torch.cat([z, g[:, :-1]], 1), g, torch.cat([g[:, 1:], z], 1), same], 2)
            ),
            ok,
        )


class LanguageModel:
    """Align SmolLM2 pieces by character position and normalize guesses over the vocabulary."""

    def __init__(s, path, tok, table, mlx):
        s.LT, s.T, s.piece = tok, table, {}
        s.tok = AutoTokenizer.from_pretrained(path)
        s.mlx = mlx
        if mlx:
            import mlx_lm
            import mlx.core as mx

            s.net, _ = mlx_lm.load(str(path))
            s.net.set_dtype(mx.float16)
            vocab = s.net.model.embed_tokens.weight.shape[0]
        else:
            s.net = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
            vocab = s.net.config.vocab_size
        s.bos = s.tok.bos_token_id if s.tok.bos_token_id is not None else s.tok.eos_token_id
        pieces = s.tok(tok.batch_decode([[i] for i in range(V)]), add_special_tokens=False)[
            "input_ids"
        ]
        s.first = np.array([q[0] if q else 0 for q in pieces], np.int64)
        p = table.p1[:V]
        share = p / np.bincount(s.first, p, len(s.tok))[s.first]
        s.share, s.iu, s.p1 = (
            np.ascontiguousarray(x, np.float32) for x in (share, table.iu, table.p1)
        )
        if s.first.min() < 0 or s.first.max() >= vocab:
            raise ValueError("Tokenizer and language model disagree")

    def split(s, toks):
        for v in toks:
            if v not in s.piece:
                s.piece[v] = s.LT.decode([int(v)])
        P = [s.piece[v] for v in toks]
        e = s.tok("".join(P), return_offsets_mapping=True, add_special_tokens=False)
        return (
            e["input_ids"],
            np.array([o[1] for o in e["offset_mapping"]]),
            np.cumsum([len(v) for v in P]),
        )

    def one(s, toks, q):
        """Compute full-vocabulary normalizers and the top five guesses at each position."""
        n = len(toks)
        T = s.T
        if q.shape[1] <= s.first.max():
            raise ValueError("Unexpected output vocabulary")
        tot, dr = np.empty((n, 2), np.float32), np.empty((n, 2), np.float32)
        W = np.empty((n, 2, K5), np.int32)
        A = [np.empty((n, 2, K5), np.float32) for _ in range(3)]
        lib.guess(
            n,
            np.asarray(toks, np.int64),
            V,
            q.shape[1],
            q,
            s.first,
            s.share,
            s.p1,
            s.iu,
            0.8,
            M2,
            T.ra,
            T.b,
            T.c,
            T.rb,
            T.oa,
            T.oc,
            K5,
            tot,
            W,
            *A,
            dr
        )
        return (tot, W, *A, dr)

    def states(s, Q):
        """Yield word-piece scores and next-token distributions aligned to received tokens."""
        n = -(-(max(len(q[0]) for q in Q) + 1) // 32) * 32
        ids = np.full((len(Q), n), s.bos)
        for i, q in enumerate(Q):
            ids[i, 1 : len(q[0]) + 1] = q[0]
        if s.mlx:
            import mlx.core as mx

            h = s.net.model(mx.array(ids))
            mx.eval(h)
            for i, (p, end, b) in enumerate(Q):
                m = len(p)
                g = s.net.model.embed_tokens.as_linear(h[i, : m + 1]).astype(mx.float32)
                g = g - mx.logsumexp(g, 1, keepdims=True)
                e = mx.exp(g)
                obs = mx.take_along_axis(g[:m], mx.array(np.asarray(p, np.int64))[:, None], 1)[
                    :, 0
                ]
                A = mx.stack([obs, -(e[:m] * g[:m]).sum(1), g[:m].max(1)], 1)
                q = e[mx.array(np.searchsorted(end, b, "right"))]
                mx.eval(A, q)
                yield np.array(A), np.array(q)
            return
        t = torch
        att = np.arange(n)[None] <= np.array([len(q[0]) for q in Q])[:, None]
        with t.no_grad():
            h = s.net.model(
                input_ids=t.tensor(ids, device="cpu"),
                attention_mask=t.tensor(att.astype(int), device="cpu"),
            ).last_hidden_state
            for i, (p, end, b) in enumerate(Q):
                m = len(p)
                g = t.log_softmax(s.net.lm_head(h[i, : m + 1]).float(), 1)
                e = g.exp()
                A = (
                    t.stack(
                        [
                            g[:m].gather(
                                1, t.tensor(np.asarray(p, np.int64), device="cpu")[:, None]
                            )[:, 0],
                            -(e[:m] * g[:m]).sum(1),
                            g[:m].amax(1),
                        ],
                        1,
                    )
                    .cpu()
                    .numpy()
                )
                yield A, e.index_select(
                    0, t.tensor(np.searchsorted(end, b, "right"), device="cpu")
                ).cpu().numpy()

    def texts(s, T):
        """Return 12 features per token plus the candidate tokens and probabilities."""
        Q = [s.split(v) for v in T]
        A, B, O = [], [], []
        for k, (a, q) in enumerate(s.states(Q)):
            A.append(a)
            B.append(s.one(T[k], np.ascontiguousarray(q)))

        for i, ((p, end, b), tk) in enumerate(zip(Q, T)):
            lp, H, mx = A[i].T
            m, n = len(p), len(tk)
            u, k = np.unique(end, return_index=True)
            last = np.concatenate([k[1:] - 1, [m - 1]])
            cum = np.concatenate([[0], np.cumsum(lp)[last]])
            at = np.concatenate([[0], u])
            L = np.interp(b, at, cum)
            a = np.concatenate([[0], b[:-1]])
            f = np.minimum(np.searchsorted(end, a, "right"), m - 1)
            ends = np.isin(np.concatenate([[0], b]), at).astype(float)
            X = np.stack(
                [np.diff(L, prepend=0) / 2, H[f], mx[f], lp[f] / 2, (ends[1:] + ends[:-1]) / 2], 1
            )
            tot, W, pi, ff, hh, dr = B[i]
            lu = np.log(s.T.p1[np.asarray(tk)])
            ln = lambda v: np.log(np.maximum(v, 1e-30))
            o = np.zeros((n, 7))
            o[1:, 0] = ln(dr[1:, 0]) - ln(tot[1:, 0])
            o[1:, 1] = ln(tot[1:, 0]) - lu[1:]
            o[1:, 2] = pi[1:, 0, 0]
            o[1:-1, 3] = ln(dr[2:, 1]) - lu[2:]
            o[1:-1, 4] = ln(tot[2:, 1]) - lu[2:]
            o[1:-1, 5] = pi[2:, 1, 0]
            o[1:, 6] = ln(dr[1:, 0]) / 2
            O.append(
                dict(
                    x=np.concatenate([X, o], 1).astype(np.float32),
                    W=W.astype(np.int64),
                    pi=pi,
                    f=ff,
                    h=hh,
                    direct=dr,
                )
            )
        return O


class Reader:
    """Default 135M reader, with no access to the prompt or the generator."""

    def __init__(
        self,
        tokenizer="unsloth/llama-3-8b",
        electra="google/electra-small-discriminator",
        model="HuggingFaceTB/SmolLM2-135M",
        mlx=False,
    ):
        self.network = Network()
        self.table = Table(ROOT / "counts.npz")
        self.tok = AutoTokenizer.from_pretrained(tokenizer)
        if len(self.tok) + 1 != self.table.V:
            raise ValueError("Expected the Llama-3-8B vocabulary")
        self.public = Public(self.table, self.tok)
        self.encoder = EditEncoder(electra, self.tok)
        self.model = LanguageModel(model, self.tok, self.table, mlx)

    def combine(self, tokens, side):
        return np.concatenate(
            [
                features(self.public, tokens),
                gap_features(self.table, tokens),
                np.clip(side, -8, 8),
            ],
            1,
        )

    @torch.inference_mode()
    def prepare_batch(self, texts):
        """Input token sequences for one condition in prompt order."""
        if any(len(t) < 2 or not all(0 <= v < V for v in t) for t in texts):
            raise ValueError("Expected at least two Llama-3 token IDs without special tokens")
        edit = []
        for start in range(0, len(texts), 32):
            batch = texts[start : start + 32]
            scores = self.encoder(batch)[0].numpy()
            edit.extend(x[: len(t)] for x, t in zip(scores, batch))
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        prepared = [None] * len(texts)
        for start in range(0, len(order), 16):
            indices = order[start : start + 16]
            guesses = self.model.texts([texts[i] for i in indices])
            for i, gs in zip(indices, guesses):
                side = np.concatenate([edit[i], gs.pop("x")], 1)
                prepared[i] = (self.combine(texts[i], side), gs)
        return prepared

    def prepare(self, tokens):
        return self.prepare_batch([tokens])[0]

    def read(self, text, key, bits, alpha=0.01):
        tokens = (
            self.tok.encode(text, add_special_tokens=False)
            if isinstance(text, str)
            else list(text)
        )
        F, guesses = self.prepare(tokens)
        return decode(tokens, F, guesses, self.network, key, bits, alpha)


if __name__ == "__main__":
    import json
    import sys

    torch.set_num_threads(2)
    request = json.load(sys.stdin)
    print(json.dumps(Reader(mlx=request.pop("mlx", False)).read(**request), allow_nan=False))
