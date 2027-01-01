"""Trellis search in both directions with five joins and list Viterbi refinement."""

import ctypes
import math
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr, logsumexp

from histories import A, Text, dedupe, chain
from watermark import Code, block_np

lib = ctypes.CDLL(str(Path(__file__).with_name("kernels.so")))
_f, _i = np.ctypeslib.ndpointer(np.float32, flags="C"), np.ctypeslib.ndpointer(np.int32, flags="C")
I, F = ctypes.c_int, ctypes.c_float
lib.lva.argtypes = [I] * 5 + [_f, _i, _f]
lib.beam.argtypes = [I] * 9 + [
    _f,
    _i,
    F,
    F,
    _i,
    _f,
    _f,
    _f,
    _i,
    _f,
    _i,
    _f,
    _f,
    I,
    _i,
    _i,
    _f,
    I,
    _i,
    _i,
    _f,
    _i,
    _f,
]
lib.ratios.argtypes = [I, I, I, _i, F, F, _f, _f, _f, _f]
lib.guessed.argtypes = [I, I, I, _i, _f, _f, F, F, _f, _f]
lib.chain.argtypes = [I, I, I, _f, _f, _f, _f, _f]
lib.ratios.restype = lib.guessed.restype = lib.chain.restype = None
NZ, ZLO, ZHI = 32, -4.2, 4.6
DZ = (ZHI - ZLO) / (NZ - 1)
ZF = np.arange(-6, 6.5001, 0.05)
PF = np.exp(-0.5 * ZF**2)
PF /= PF.sum()


def lva(code, S, J):
    p = np.empty((J, code.L), np.int32)
    s = np.empty(J, np.float32)
    n = lib.lva(code.q, code.Q, code.L, code.D, J, np.ascontiguousarray(S, np.float32), p, s)
    if n < 0:
        raise MemoryError("list Viterbi")
    return (p[:n], s[:n].astype(np.float64))


def project(C, p, n=None):
    """Projections (rows, paths) of transition paths p (paths, L)."""
    o = np.zeros((len(C) if n is None else n, len(p)), np.float32)
    for l in range(p.shape[1]):
        o += C[: len(o), l][:, p[:, l]]
    return o


def contributions(t, rows, vec):
    """Project each pair onto the centered trellis transitions."""
    C = np.empty((len(rows), t.L, t.A), np.float32)
    B = t.B.astype(np.float32)
    for i, p in enumerate(rows):
        X = vec(p)
        np.subtract(X, np.einsum("la,la->l", X, B)[:, None], out=C[i])
    C /= t.c
    return C


def mirror(t):
    """Reverse the base-q digits of each transition for the backward beam."""
    n = t.r + 1
    a = np.arange(t.A)
    o = np.zeros_like(a)
    for _ in range(n):
        o = o * t.q + a % t.q
        a = a // t.q
    return o.astype(np.int32)


class Steps:
    """Piecewise-linear approximations of ratio tables by remaining variance."""

    def __init__(self, t, ng=16):
        sd = np.sqrt(np.maximum(1 - np.cumsum(1 - 1 / t.n_l) / t.c2, 0))
        sd[-1] = 0
        lv = np.round(sd * (ng - 1)).astype(int)
        u = np.unique(lv)
        self.grp = np.searchsorted(u, lv).astype(np.int32)
        self.sd = np.array([sd[lv == x].mean() for x in u])
        self.last = int(self.grp[-1])
        self.K = np.empty((len(u), NZ, len(ZF)), np.float32)
        self.rev = mirror(t)
        zi = ZLO + DZ * np.arange(NZ)
        zf = np.clip(ZF, ZLO, ZHI)
        B = np.maximum(1 - np.abs(zf[:, None] - zi[None]) / DZ, 0)
        w = PF + 1e-5
        Q = np.linalg.solve(B.T @ (w[:, None] * B) + 1e-9 * np.eye(NZ), B.T * w[None])
        for g, s in enumerate(self.sd):
            k = np.eye(len(ZF)) if s < 0.04 else np.exp(-0.5 * ((ZF[None] - ZF[:, None]) / s) ** 2)
            self.K[g] = Q @ (k / k.sum(1, keepdims=True))


class Edit:
    """Compute an approximate score for every path in the beam."""

    def __init__(s, x, out, st, levels):
        s.x, s.st, s.K = x, st, len(x.h)
        E = -log_ndtr(ZF)[None]
        D = A[:, None] * np.exp(-(A[:, None] - 1) * E)
        B = np.zeros((x.N, 8, len(ZF)))
        B[:, 0] = np.exp(out[0][x.t]) @ D
        s.W = np.ascontiguousarray(
            np.maximum(np.tensordot(st.K, B.astype(np.float32), axes=(2, 2)), 0).transpose(
                0, 2, 3, 1
            ),
            np.float32,
        )
        s.H = np.empty((len(st.sd), 1, 8, NZ), np.float32)
        T = np.maximum(np.einsum("gif,rf->gri", st.K, (levels @ D).astype(np.float32)), 0)
        T = np.concatenate([T, np.ones_like(T[:, :1])], 1)
        s.GT = np.ascontiguousarray(
            T[:, x.lev] if len(x.lev) else np.zeros((len(st.K), 1, NZ)), np.float32
        )

    def beam(s, t, C, M, e, back, steps):
        x, st = s.x, s.st
        p = np.empty((M, t.L), np.int32)
        m = np.empty(M, np.float32)
        rows = x.NR
        positions = np.array([t.L - i if back else i for i in steps], np.int32)
        count = len(positions)
        survivors = (
            np.zeros(count, np.int32),
            np.empty((count, rows, M), np.float32),
            np.empty((count, M, t.L), np.int32),
            np.empty((count, M), np.float32),
        )
        n = lib.beam(
            x.N,
            0,
            x.NG,
            x.NS,
            t.L,
            t.D,
            t.q,
            t.Q,
            M,
            C,
            x.off,
            ZLO,
            1 / DZ,
            st.grp,
            s.W,
            s.H,
            x.h[e],
            x.gof,
            x.gw[e],
            x.sof,
            x.sw[e],
            s.GT,
            back,
            st.rev,
            p,
            m,
            count,
            positions,
            *survivors
        )
        if n <= 0:
            raise MemoryError("beam")
        return (p[:n], m[:n]), survivors

    def all(s, z, only=None):
        x, g = s.x, s.st.last
        z = np.ascontiguousarray(z, np.float32)
        n = z.shape[1]
        b = x.N + x.R
        S = np.empty((x.N, n), np.float32)
        lib.ratios(x.N, x.R, n, x.off, ZLO, 1 / DZ, s.W[g], s.H[g], z[:b].copy(), S)
        O = []
        for e in range(s.K) if only is None else [only]:
            X, Y = np.zeros((x.N, n), np.float32), np.zeros((x.N, n), np.float32)
            if x.NG:
                lib.guessed(
                    x.N,
                    b,
                    n,
                    x.gof,
                    x.gw[e],
                    np.ascontiguousarray(s.GT[g][: 2 * x.NG]),
                    ZLO,
                    1 / DZ,
                    z,
                    X,
                )
            if x.NS:
                lib.guessed(
                    x.N,
                    b + 2 * x.NG,
                    n,
                    x.sof,
                    x.sw[e],
                    np.ascontiguousarray(s.GT[g][2 * x.NG :]),
                    ZLO,
                    1 / DZ,
                    z,
                    Y,
                )
                Y -= x.ss[e][:, None]
            o = np.empty((1, n), np.float32)
            lib.chain(x.N, n, 1, S, X, np.ascontiguousarray(Y), x.h[e][None].copy(), o)
            O.append(o[0])
        return np.stack(O)

    def one(s, z, e):
        return s.all(z, e)[0]

    def score(s, z):
        s.last = s.all(z)
        return logsumexp(s.last, 0) - math.log(s.K), s.last.argmax(0)


def pairs(nf, sf, nb, sb, mf, mb, cap):
    """Join prefixes and suffixes with equal states, ranked by summed partial scores."""
    of, ob = (np.argsort(sf, kind="stable"), np.argsort(sb, kind="stable"))
    S = np.intersect1d(sf, sb)
    a0, a1, b0, b1 = (
        np.searchsorted(sf[of], S),
        np.searchsorted(sf[of], S, "right"),
        np.searchsorted(sb[ob], S),
        np.searchsorted(sb[ob], S, "right"),
    )
    I, J = ([], [])
    for u, v, w, x in zip(a0, a1, b0, b1):
        p, q = (of[u:v], ob[w:x])
        I.append(np.repeat(p, len(q)))
        J.append(np.tile(q, len(p)))
    if not I:
        return (np.zeros(0, int), np.zeros(0, int))
    I, J = (np.concatenate(I), np.concatenate(J))
    if len(I) > cap:
        k = np.argpartition(-(mf[I] + mb[J]), cap)[:cap]
        I, J = (I[k], J[k])
    return (I, J)


def meet(E, t, e, steps, F, B, cap=32768, top=96, chunk=4096):
    """Best joined paths (forward transitions) of one explanation over all joins."""
    P, G = ([], [])
    for k, l in enumerate(steps):
        (nf, zf, pf, mf), (nb, zb, pb, mb) = [
            (int(o[0][k]), o[1][k], o[2][k], o[3][k]) for o in (F, B)
        ]
        I, J = pairs(nf, pf[:nf, l - 1] % t.Q, nb, pb[:nb, l] // t.q, mf, mb, cap)
        s = np.empty(len(I), np.float32)
        for c in range(0, len(I), chunk):
            i, j = (I[c : c + chunk], J[c : c + chunk])
            s[c : c + chunk] = E.one(zf[:, i] + zb[:, j], e)
        if len(I):
            h = np.argpartition(-s, min(top, len(s)) - 1)[:top]
            P.append(np.concatenate([pf[I[h], :l], pb[J[h], l:]], 1))
            G.append(s[h])
    return (
        (np.concatenate(P), np.concatenate(G))
        if P
        else (np.zeros((0, t.L), np.int32), np.zeros(0))
    )


def search(
    code,
    C,
    E,
    info,
    sched=(1024, 4096),
    focus=(4, 2),
    refine=2,
    Jin=1024,
    keep=384,
    joins=5,
    cap=32768,
):
    """Keep the two highest scores with distinct, parity-valid messages."""
    t = code.t
    NR = E.x.NR
    lim = code.b * math.log(2) + 8 + math.log(10)
    H = {"ok": None, "any": None}
    TOPS = {}
    done, best = set(), {}
    steps = sorted({int(round(v)) for v in np.linspace(0, t.L, joins + 2)[1:-1]}) if joins else []

    def consider(p, m, tag):
        u = t.msgs_of(p)
        ok = ((u[:, : code.b].astype(int) @ code.P) % 2 == u[:, code.b :]).all(1)
        if m is not None and len(p) > keep:
            i = np.zeros(len(p), bool)
            i[np.argpartition(-m, keep - 1)[:keep]] = True
            i |= ok
            p, u, ok = p[i], u[i], ok[i]
        g, w = E.score(project(C, p, NR))
        best[tag[1]] = max(best.get(tag[1], -np.inf), float(g.max()))
        if ok.any():
            gi = np.where(ok, g, -np.inf)
            k = min(8, int(ok.sum()))
            top = np.argpartition(-gi, k - 1)[:k]
            for q in top:
                key = u[q, : code.b].tobytes()
                v = float(g[q])
                if v > TOPS.get(key, -np.inf):
                    TOPS[key] = v
            if len(TOPS) > 64:
                for key in sorted(TOPS, key=TOPS.get)[: len(TOPS) - 16]:
                    del TOPS[key]
        for name, mk in (("any", np.ones(len(p), bool)), ("ok", ok)):
            if mk.any():
                q = int(np.argmax(np.where(mk, g, -np.inf)))
                if H[name] is None or g[q] > H[name][0]:
                    H[name] = (float(g[q]), u[q].copy(), p[q].copy(), int(w[q]), tag)

        return H["ok"] is not None and ((H["ok"][0] >= lim and H["ok"][0] >= H["any"][0] - 1e-3))

    def fin():
        if H["ok"] is None:
            info.update(second=-np.inf, path=None)
            return None, -np.inf
        ans = H["ok"][1][: code.b]
        key = ans.tobytes()
        rest = [v for k2, v in TOPS.items() if k2 != key]
        info.update(second=max(rest, default=-np.inf), path=H["ok"][2].copy())
        return ans, H["ok"][0]

    for i, M in enumerate(sched):
        for e in (
            range(E.K)
            if i == 0
            else sorted(range(E.K), key=lambda e: -best[e])[: focus[min(i, len(focus) - 1)]]
        ):
            O = []
            for back in (0, 1):
                r, survivors = E.beam(t, C, M, e, back, steps)
                O.append(survivors)
                if consider(*r, (M, e, "fb"[back])):
                    return fin()
            if steps:
                p, g = meet(E, t, e, steps, *O, cap=cap)
                O = None
                if len(p) and consider(p, g, (M, e, "meet")):
                    return fin()
            for _ in range(refine):
                T, u, p, w, _t = H["any"]
                key = u.tobytes()
                if key in done:
                    break
                done.add(key)
                n = NR
                z = project(C, p[None], n)
                Z = np.repeat(z, 2 * n, 1)
                j = np.arange(n)
                Z[j, j] += 0.1
                Z[j, n + j] -= 0.1
                s = E.one(Z, w)
                a = np.maximum((s[:n] - s[n:]) / 0.2, 0).astype(np.float32)
                q, _ = lva(t, np.tensordot(a, C[:n], axes=(0, 0)), Jin)
                if consider(q, None, (M, e, "near")):
                    return fin()
    return fin()


def finish(code, C, x, out, levels, alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie between 0 and 1")
    info = {}
    E = Edit(x, out, Steps(code.t), levels)
    answer, best = search(code, C, E, info)
    if answer is None:
        return dict(message=None, claimed=False, log_evidence=None, lead=None)
    level, _ = dedupe(x, len(levels))
    z = project(C, info["path"][None])[:, 0]
    evidence = chain(x, out[0], levels, z, level)
    lead = best - info["second"]
    margin = -math.log(alpha)
    claim = evidence >= code.b * math.log(2) + margin and lead >= margin
    return dict(
        message="".join(map(str, answer)),
        claimed=bool(claim),
        log_evidence=evidence,
        lead=lead if math.isfinite(lead) else None,
    )


def decode(toks, features, guesses, network, key, bits, alpha=0.01):
    """Decode a continuation. The candidate search uses only the supplied key and text features."""
    if bits not in (32, 64) or len(toks) < 2 or features.shape != (len(toks), 101):
        raise ValueError("Expected 32 or 64 bits, at least two tokens and 101 features per token")
    if not 0 <= key < 2**64:
        raise ValueError("Expected an unsigned 64-bit key")
    out = network(features.astype(np.float64))
    x = Text(toks, out, guesses)
    code = Code(bits)
    t = code.t

    def vector(pair):
        return block_np(key, pair[0], pair[1], 0, t.L * t.A).reshape(t.L, t.A)

    C = contributions(t, x.rows, vector)
    return finish(code, C, x, out, network.lev, alpha)
