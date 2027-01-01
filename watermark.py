"""Watermarking with a trellis code, eight parity bits and a renewal race."""

import numpy as np
from scipy.special import log_ndtr


class PathCode:
    """PathMark trellis with two-bit symbols and four trailing zeros."""

    def __init__(self, b, k=2, r=4):
        assert b % k == 0
        self.b, self.k, self.r = (b, k, r)
        self.q = q = 2**k
        self.Q = Q = q**r
        self.D = D = b // k
        self.L = L = D + r
        self.A = q * Q
        reach_state = np.zeros(Q, bool)
        reach_state[0] = True
        self.reach = np.zeros((L, self.A), bool)
        for l in range(L):
            allowed = range(q) if l < D else (0,)
            nxt = np.zeros(Q, bool)
            for s in np.nonzero(reach_state)[0]:
                for d in allowed:
                    a = q * s + d
                    self.reach[l, a] = True
                    nxt[a % Q] = True
            reach_state = nxt
        self.n_l = self.reach.sum(1).astype(float)
        h = np.array([min(l + 1, D) - max(1, l + 1 - r) + 1 for l in range(L)])
        assert (self.n_l == q**h).all()
        self.B = self.reach / self.n_l[:, None]
        self.c2 = float((1 - 1 / self.n_l).sum())
        self.c = self.c2**0.5

    def symbols(self, msg):
        m = np.asarray(msg).reshape(self.D, self.k)
        return (m * (1 << np.arange(self.k - 1, -1, -1))).sum(1)

    def bits(self, sym):
        sym = np.asarray(sym)
        return (
            (sym[..., None] >> np.arange(self.k - 1, -1, -1) & 1)
            .reshape(*sym.shape[:-1], -1)
            .astype(np.uint8)
        )

    def path(self, msg):
        d = np.concatenate([self.symbols(msg), np.zeros(self.r, int)])
        a = np.empty(self.L, int)
        s = 0
        for l in range(self.L):
            a[l] = self.q * s + d[l]
            s = a[l] % self.Q
        assert s == 0
        return a

    def direction(self, msg):
        U = -self.B.copy()
        U[np.arange(self.L), self.path(msg)] += 1.0
        return (U / self.c).astype(np.float32)

    def msgs_of(self, paths):
        return self.bits(paths[:, : self.D] % self.q)


class Code:
    """Append the parity bits before mapping a message to its unit vector."""

    def __init__(self, b, c=8, k=2, r=4):
        self.b, self.c = (b, c)
        self.t = PathCode(b + c, k, r)
        self.P = (
            np.random.default_rng(2000 + 31 * b + c).integers(0, 2, (b, c)).astype(np.uint8)
            if c
            else np.zeros((b, 0), np.uint8)
        )

    def full(self, msg):
        m = np.asarray(msg, np.uint8)
        return np.concatenate([m, m.astype(int) @ self.P % 2]).astype(np.uint8)

    def direction(self, msg):
        return self.t.direction(self.full(msg))


M1, M2, GA = 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0x9E3779B97F4A7C15
K = dict(
    c=(0x100000001B3, 0x1234567),
    v=(0x9E3779B1, 0x7654321),
    n=(0x2545F4914F6CDD1D, 0xABCDEF),
    j=(0xD6E8FEB86659FD93, 0x51ED27),
)
X2 = 0xD1B54A32D192ED03
U = np.uint64


def mix_np(x):
    z = x + U(GA)
    z = (z ^ (z >> U(30))) * U(M1)
    z = (z ^ (z >> U(27))) * U(M2)
    return z ^ (z >> U(31))


def seed_np(key, c, v, n):
    with np.errstate(over="ignore"):
        h = mix_np(U(key) ^ mix_np(np.asarray(c, U) * U(K["c"][0]) + U(K["c"][1])))
        h = mix_np(h ^ mix_np(np.asarray(v, U) * U(K["v"][0]) + U(K["v"][1])))
        return mix_np(h ^ mix_np(np.asarray(n, U) * U(K["n"][0]) + U(K["n"][1])))


def block_np(key, c, v, n, J):
    """(len(c), J) float32 normals."""
    h = seed_np(key, np.atleast_1d(c), np.atleast_1d(v), np.atleast_1d(n))
    with np.errstate(over="ignore"):
        a = mix_np(h[:, None] ^ mix_np(np.arange(J, dtype=U) * U(K["j"][0]) + U(K["j"][1]))[None])
        b = mix_np(a ^ U(X2))
    u1 = ((a >> U(40)).astype(np.float32) + 0.5) / 16777216.0
    u2 = ((b >> U(40)).astype(np.float32) + 0.5) / 16777216.0
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(np.float32(2 * np.pi) * u2)


class Sampler:
    """One instance per continuation. Give draw() the candidate IDs and probabilities."""

    def __init__(self, key, bits, rng=None):
        if len(bits) not in (32, 64) or not set(bits) <= set("01"):
            raise ValueError("Expected a 32- or 64-bit binary string")
        if not 0 <= key < 2**64:
            raise ValueError("Expected an unsigned 64-bit key")
        self.key = key
        self.direction = Code(len(bits)).direction([int(bit) for bit in bits]).ravel()
        self.rng = np.random.default_rng() if rng is None else rng
        self.previous = None
        self.remaining = {}
        self.renewals = {}

    def draw(self, ids, probabilities):
        ids = np.asarray(ids, dtype=np.int64)
        p = np.asarray(probabilities, dtype=np.float64)
        if (
            ids.ndim != 1
            or p.shape != ids.shape
            or len(set(ids)) != len(ids)
            or np.any(ids < 0)
            or not np.isfinite(p).all()
            or np.any(p < 0)
            or p.sum() <= 0
        ):
            raise ValueError(
                "Expected distinct token IDs and nonnegative probabilities with positive sum"
            )
        ids, p = ids[p > 0], p[p > 0]
        p = p / p.sum()
        if self.previous is None:
            self.previous = int(self.rng.choice(ids, p=p))
            return self.previous
        pairs = [(self.previous, int(v)) for v in ids]
        new = [k for k in pairs if k not in self.remaining]
        for i in range(0, len(new), 16):
            batch = new[i : i + 16]
            g = block_np(
                self.key,
                self.previous,
                [k[1] for k in batch],
                [self.renewals.get(k, 0) for k in batch],
                len(self.direction),
            )
            clocks = -log_ndtr((g @ self.direction).astype(np.float64))
            self.remaining.update(zip(batch, clocks))
        # Decrease every active clock by the elapsed time and renew the winner.
        time = np.array([self.remaining[k] for k in pairs]) / p
        chosen = int(np.argmin(time))
        for pair, prob in zip(pairs, p):
            self.remaining[pair] -= time[chosen] * prob
        winner = pairs[chosen]
        del self.remaining[winner]
        self.renewals[winner] = self.renewals.get(winner, 0) + 1
        self.previous = winner[1]
        return self.previous
