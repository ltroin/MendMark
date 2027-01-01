"""Network inference, edit histories and the claim score of Appendix A."""

import math
from pathlib import Path

import numpy as np
from scipy.special import expit, log_ndtr, log_softmax, logsumexp, softmax, erf

A = 1 / np.logspace(-4.5, 0, 46)
ED = np.log([1e-6, 1e-5, 1e-4, 5e-4, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.4])
NL = len(ED) + 1


class Network:
    """The 101 input columns predict 46 log weights and four sets of seven logits."""

    def __init__(self):
        with np.load(Path(__file__).with_name("reader.npz"), allow_pickle=False) as weights:
            self.P = {k: weights[k].astype(np.float64) for k in weights.files}
        self.lev = np.exp(log_softmax(self.P["lev"], 1))

    def lin(self, n, x):
        return x @ self.P[n + ".weight"].T + self.P[n + ".bias"]

    def __call__(self, F):
        P = self.P
        g = lambda v: 0.5 * v * (1 + erf(v / math.sqrt(2)))
        x = g(self.lin("i.3", g(self.lin("i.0", (F - P["m"]) / P["s"]))))
        n = len(x)
        for j, q in enumerate((1, 2, 4)):
            u = x.mean(0)
            s = np.sqrt(((x - u) ** 2).mean(0) + 1e-6)
            W = P[f"c.{j}.weight"]
            y = np.zeros_like(x) + P[f"c.{j}.bias"]
            pad = np.pad(x, ((2 * q, 2 * q), (0, 0)))
            for k in range(5):
                y += pad[k * q : k * q + n] @ W[:, :, k].T
            x = x + g(y + self.lin(f"gl.{j}", np.concatenate([u, s])[None]))
        y = g(self.lin("o", x))
        r = self.lin("rate", y)
        return r - logsumexp(r, 1, keepdims=True), self.lin("ch", y).reshape(n, 4, 7)


class Text:
    """Track the first occurrence of each received pair and both sides of each guess."""

    def __init__(s, toks, out, gs, keep=0.04):
        first = {}
        for j in range(1, len(toks)):
            first.setdefault((int(toks[j - 1]), int(toks[j])), j)
        s.t = np.array(list(first.values()), dtype=int)
        s.N, s.R, s.win = len(first), 0, list(first)
        s.off = np.zeros(s.N + 1, np.int32)
        _, o = out
        t = s.t
        K = o.shape[1]
        tk = [int(v) for v in toks]
        cont = np.concatenate([[0], np.diff(t) == 1]).astype(np.float32)
        p = expit(o[..., :5])
        sh = softmax(np.concatenate([np.zeros_like(o[..., :1]), o[..., 5:7]], -1), -1)
        q = np.maximum(t - 1, 0)
        b, k1, k0, m = (p[t, :, c] for c in (0, 1, 2, 4))
        kp = p[q, :, 3]
        hs = (1 - p[q, :, 1]) * k0 * cont[:, None]
        dig = lambda v: int(np.digitize(math.log(max(float(v), 1e-30)), ED))
        L = [[[] for _ in range(s.N)] for _ in (0, 1)]

        def words(j, k, w, wt, n):
            l = tk[j - 1 - k]
            for u, v, f, h in zip(gs["W"][j, k], gs["pi"][j, k], gs["f"][j, k], gs["h"][j, k]):
                if v > 0:
                    L[k][n].append(
                        (
                            float(w.max() * v),
                            wt * float(v),
                            (l, int(u)),
                            (int(u), tk[j]),
                            NL + dig(f),
                            dig(h),
                        )
                    )

        for n, j in enumerate(t):
            if (b[n] * m[n]).max() >= keep:
                words(j, 0, b[n] * m[n], m[n], n)
            if cont[n] and j >= 2:
                r = hs[n] * sh[j - 1, :, 1]
                if r.max() >= keep:
                    words(j, 1, r, sh[j - 1, :, 1], n)
                a = (tk[j - 2], tk[j])
                L[1][n].append(
                    (
                        float((hs[n] * sh[j - 1, :, 2]).max()),
                        sh[j - 1, :, 2],
                        a,
                        a,
                        NL + dig(gs["direct"][j, 1]),
                        2 * NL,
                    )
                )
        s.rows, s.lev, X = list(s.win), [], []
        for g in L:
            of, w = [0], []
            for n in range(s.N):
                for c, wt, a, d, e, f in sorted(
                    (v for v in g[n] if v[0] >= keep), key=lambda v: -v[0]
                )[:8]:
                    s.rows += [a, d]
                    s.lev += [e, f]
                    w.append(wt)
                of.append(len(w))
            X.append((np.array(of, np.int32), np.array(w + [np.zeros(K)], np.float32)))
        (s.gof, gw), (s.sof, sw) = X
        s.NG, s.NS = len(gw) - 1, len(sw) - 1
        s.NR = len(s.rows)
        s.gw, s.sw = ([np.ascontiguousarray(w[:, k]) for k in range(K)] for w in (gw, sw))
        s.lev = np.array(s.lev, int)
        s.h, s.ss = [], []
        for k in range(K):
            sg = np.array([s.gw[k][u:v].sum() for u, v in zip(s.gof[:-1], s.gof[1:])])
            h = np.zeros((s.N, 9), np.float32)
            h[:, 0], h[:, 1], h[:, 2], h[:, 3], h[:, 4], h[:, 5], h[:, 6], h[:, 7], h[:, 8] = (
                1 - b[:, k],
                b[:, k] * (1 - sg),
                1,
                k1[:, k],
                k0[:, k],
                kp[:, k],
                cont,
                b[:, k],
                hs[:, k],
            )
            s.h.append(np.ascontiguousarray(h))
            s.ss.append(
                np.array([s.sw[k][u:v].sum() for u, v in zip(s.sof[:-1], s.sof[1:])], np.float32)
            )


def dedupe(x, one):
    """Use unit ratios for pairs that could occur twice in one history."""
    use = {tuple(p): [("S", n)] for n, p in enumerate(x.win)}
    lev = x.lev.copy()
    cut = 0
    j = 0
    for kind, of in (("X", x.gof), ("Y", x.sof)):
        for n in range(x.N):
            for _ in range(of[n], of[n + 1]):
                for h in (0, 1):
                    if lev[2 * j + h] == one:
                        continue
                    p = tuple(x.rows[x.N + 2 * j + h])
                    U = use.get(p, [])
                    bad = any(
                        (
                            not (m == n or (abs(m - n) == 1 and (kind if n > m else k) == "Y"))
                            for k, m in U
                        )
                    )
                    if bad:
                        lev[2 * j + h] = one
                        cut += 1
                    else:
                        use.setdefault(p, []).append((kind, n))
                j += 1
    return (lev, cut)


def chain(x, lw, L, z, lev):
    """Compute the log of the mean likelihood ratio over four chains using the exact formulas."""
    E = -log_ndtr(z.astype(np.float64))
    la = np.log(A)
    S = np.exp(logsumexp(lw[x.t] + la - (A - 1) * E[: x.N, None], 1))
    tab = np.concatenate(
        [
            np.log(np.maximum(L, 1e-300)),
            np.where(np.arange(len(A)) == len(A) - 1, 0.0, -np.inf)[None],
        ]
    )
    r = np.exp(logsumexp(tab[lev] + la - (A - 1) * E[x.N :, None], 1)) if len(lev) else np.zeros(0)
    r = r.reshape(-1, 2).prod(1) if len(r) else r
    o = []
    for k in range(len(x.h)):
        h = x.h[k].astype(np.float64)
        gw, sw = (x.gw[k].astype(np.float64), x.sw[k].astype(np.float64))
        X = np.array([gw[a:b] @ r[a:b] for a, b in zip(x.gof[:-1], x.gof[1:])])
        q = r[x.NG :]
        Y = np.array([sw[a:b] @ (q[a:b] - 1) for a, b in zip(x.sof[:-1], x.sof[1:])])
        # Carry the normalized masses A, B and the previous A from Appendix A.
        a, b, p, s = (1.0, 0.0, 0.0, 0.0)
        for n in range(x.N):
            e = h[n, 0] * S[n] + h[n, 1] + h[n, 7] * X[n]
            k1, k0, kp = (h[n, 3], h[n, 4], h[n, 5])
            if h[n, 6] > 0:
                a, b, p = (
                    a * e * k1 + b * k0 + p * h[n, 8] * Y[n],
                    a * (1 - k1) + b * (1 - k0),
                    a,
                )
            else:
                t = a + b
                a, b, p = (
                    t * (kp * e * k1 + (1 - kp) * k0),
                    t * (kp * (1 - k1) + (1 - kp) * (1 - k0)),
                    t * kp,
                )
            # Rescale at every step and accumulate the log normalizer.
            c = a + b
            s += math.log(c)
            a, b, p = (a / c, b / c, p / c)
        o.append(s)
    return float(logsumexp(o) - math.log(len(o)))
