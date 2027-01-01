// Beam search, bidirectional joins and the edit-history recursion.
// The first N rows represent received pairs. The remaining rows hold
// pairs on either side of a missing token or across an insertion.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#define NK 32
typedef float v8 __attribute__((vector_size(32)));
static inline v8 ld(const float *p) {
    v8 a;
    memcpy(&a, p, 32);
    return a;
}
static float kth(float *a, int n, int k) {
    int l = 0, r = n - 1;
    while (l < r) {
        float p = a[(l + r) >> 1];
        int i = l, j = r;
        while (i <= j) {
            while (a[i] > p)
                i++;
            while (a[j] < p)
                j--;
            if (i <= j) {
                float t = a[i];
                a[i] = a[j];
                a[j] = t;
                i++;
                j--;
            }
        }
        if (k <= j)
            r = j;
        else if (k >= i)
            l = i;
        else
            break;
    }
    return a[k];
}

typedef struct {
    const float *z1, *x1, *z2, *x2;
    float v1[NK], s1[NK], v2[NK], s2[NK], w;
} Guess;
#define MAXG 8
typedef struct {
    float v[8][NK], s[8][NK];
    float rv[NK][8], rs[NK][8];
    float v1[NK], s1[NK];
    const float *z, *x;
} Row;
static void prep(Row *o, const float *w, int single) { // w [8][NK]
    for (int j = 0; j < 8; j++)
        for (int i = 0; i < NK; i++) {
            float d = i + 1 < NK ? w[j * NK + i + 1] - w[j * NK + i] : 0;
            o->v[j][i] = o->rv[i][j] = w[j * NK + i];
            o->s[j][i] = o->rs[i][j] = d;
        }
    if (single)
        for (int i = 0; i < NK; i++) {
            float a = 0, b = 0;
            for (int j = 0; j < 8; j++) {
                a += o->v[j][i];
                b += o->s[j][i];
            }
            o->v1[i] = a;
            o->s1[i] = b;
        }
}

static inline float look(const float *v, const float *s, float z, float lo, float inv) {
    float u = (z - lo) * inv;
    u = u < 0 ? 0 : u;
    u = u > NK - 1.001f ? NK - 1.001f : u;
    int i = (int)u;
    return v[i] + s[i] * (u - i);
}
static void plain(const Row *w, int k, int m0, int n, int q, int qq, const int *st, float lo, float inv,
                  const float *h, float *A, float *B, const Guess *G, int ng, float *P, const Guess *K,
                  int nk, float wk, int keep) {
    const float hx = h[0], hy = h[1], hr = h[2], kK = h[3], kR = h[4], kp = h[5];
    const int cont = h[6] > 0.5f;
    const float hg = h[7];
    for (int m = m0; m < n; m++)
        for (int d = 0; d < qq; d++) {
            v8 p = {1, 1, 1, 1, 1, 1, 1, 1};
            float s;
            for (int r = 0; r < k; r++) {
                float u = (w[r].z[m] + (w[r].x ? w[r].x[q * st[m] + d] : 0.0f) - lo) * inv;
                u = u < 0 ? 0 : u;
                u = u > NK - 1.001f ? NK - 1.001f : u;
                int i = (int)u;
                float f = u - i;
                if (k == 1) {
                    s = w[r].v1[i] + w[r].s1[i] * f;
                    goto done;
                }
                p *= ld(w[r].rv[i]) + ld(w[r].rs[i]) * f;
            }
            s = p[0] + p[1] + p[2] + p[3] + p[4] + p[5] + p[6] + p[7];
        done:;
            float ex = 0;
            for (int c = 0; c < ng; c++) {
                int tr = q * st[m] + d;
                ex += G[c].w *
                      look(G[c].v1, G[c].s1, G[c].z1[m] + (G[c].x1 ? G[c].x1[tr] : 0.0f), lo, inv) *
                      look(G[c].v2, G[c].s2, G[c].z2[m] + (G[c].x2 ? G[c].x2[tr] : 0.0f), lo, inv);
            }
            ex *= hg;
            float a = A[m * qq + d], b = B[m * qq + d], t = a + b;
            if (!cont) {
                a = t * kp;
                b = t * (1 - kp);
            }
            float sk = 0;
            if (nk) {
                int tr = q * st[m] + d;
                for (int c = 0; c < nk; c++)
                    sk += K[c].w *
                          look(K[c].v1, K[c].s1, K[c].z1[m] + (K[c].x1 ? K[c].x1[tr] : 0.0f), lo, inv) *
                          look(K[c].v2, K[c].s2, K[c].z2[m] + (K[c].x2 ? K[c].x2[tr] : 0.0f), lo, inv);
                sk = (sk - wk) * h[8] * P[m * qq + d];
            }
            if (keep)
                P[m * qq + d] = a;
            A[m * qq + d] = a * (hx * s + hy + ex) * kK + b * hr * kR + sk;
            B[m * qq + d] = hr * (a * (1 - kK) + b * (1 - kR));
        }
}

#ifdef __AVX512F__
static inline __m512 look16(const float *v, const float *s, __m512 z, __m512 vlo, __m512 vi,
                            __m512 top) {
    __m512 u =
        _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(z, vlo), vi), _mm512_setzero_ps()), top);
    __m512i i = _mm512_cvttps_epi32(u);
    __m512 f = _mm512_sub_ps(u, _mm512_cvtepi32_ps(i));
    return _mm512_fmadd_ps(_mm512_permutex2var_ps(_mm512_loadu_ps(s), i, _mm512_loadu_ps(s + 16)), f,
                           _mm512_permutex2var_ps(_mm512_loadu_ps(v), i, _mm512_loadu_ps(v + 16)));
}
static inline __m512 sum16(const float *z, const float *x, int m, int a0, int a1, int a2, int a3,
                           __m512i rep) {
    __m512 xx = _mm512_castps128_ps512(_mm_loadu_ps(x + a0));
    xx = _mm512_insertf32x4(xx, _mm_loadu_ps(x + a1), 1);
    xx = _mm512_insertf32x4(xx, _mm_loadu_ps(x + a2), 2);
    xx = _mm512_insertf32x4(xx, _mm_loadu_ps(x + a3), 3);
    return _mm512_add_ps(xx, _mm512_permutexvar_ps(rep, _mm512_castps128_ps512(_mm_loadu_ps(z + m))));
}
#endif
#ifdef __ARM_NEON
static inline float32x4_t look4(const float *pr, float32x4_t z, float32x4_t vlo, float32x4_t vi,
                                float32x4_t top) { // pr: value, slope pairs
    float32x4_t u = vminq_f32(vmaxq_f32(vmulq_f32(vsubq_f32(z, vlo), vi), vdupq_n_f32(0)), top);
    int32x4_t i = vcvtq_s32_f32(u);
    float32x4_t f = vsubq_f32(u, vcvtq_f32_s32(i));
    float32x4_t g = vcombine_f32(vld1_f32(pr + 2 * vgetq_lane_s32(i, 0)),
                                 vld1_f32(pr + 2 * vgetq_lane_s32(i, 1))),
                e = vcombine_f32(vld1_f32(pr + 2 * vgetq_lane_s32(i, 2)),
                                 vld1_f32(pr + 2 * vgetq_lane_s32(i, 3)));
    return vfmaq_f32(vuzp1q_f32(g, e), vuzp2q_f32(g, e), f);
}
static inline void pairs(const float *v, const float *s, float *o) {
    for (int i = 0; i < NK; i++) {
        o[2 * i] = v[i];
        o[2 * i + 1] = s[i];
    }
}
#endif
static void token(const Row *w, int k, int n, int q, int qq, const int *st, float lo, float inv,
                  const float *h, float *A, float *B, const Guess *G, int ng, float *Pv, const Guess *K,
                  int nk, float wk, int keep) {
    int m = 0;
#ifdef __AVX512F__
    if (q == 4 && qq == 4 && w[0].x) {
        const __m512i rep = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
        const __m512 vlo = _mm512_set1_ps(lo), vi = _mm512_set1_ps(inv),
                     top = _mm512_set1_ps(NK - 1.001f), zero = _mm512_setzero_ps(),
                     hx = _mm512_set1_ps(h[0]), hy = _mm512_set1_ps(h[1]), kK = _mm512_set1_ps(h[3]),
                     rkR = _mm512_set1_ps(h[2] * h[4]), kp = _mm512_set1_ps(h[5]),
                     qp = _mm512_set1_ps(1 - h[5]), rqK = _mm512_set1_ps(h[2] * (1 - h[3])),
                     rqR = _mm512_set1_ps(h[2] * (1 - h[4])), hg = _mm512_set1_ps(h[7]);
        const int cont = h[6] > 0.5f;
        for (; m + 4 <= n; m += 4) {
            __m512 P[8], S;
            const int a0 = 4 * st[m], a1 = 4 * st[m + 1], a2 = 4 * st[m + 2], a3 = 4 * st[m + 3];
            for (int r = 0; r < k; r++) {
                const float *x = w[r].x;
                __m512 xx = _mm512_castps128_ps512(_mm_loadu_ps(x + a0));
                xx = _mm512_insertf32x4(xx, _mm_loadu_ps(x + a1), 1);
                xx = _mm512_insertf32x4(xx, _mm_loadu_ps(x + a2), 2);
                xx = _mm512_insertf32x4(xx, _mm_loadu_ps(x + a3), 3);
                __m512 u = _mm512_add_ps(
                    xx, _mm512_permutexvar_ps(rep, _mm512_castps128_ps512(_mm_loadu_ps(w[r].z + m))));
                u = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(u, vlo), vi), zero), top);
                __m512i i = _mm512_cvttps_epi32(u);
                __m512 f = _mm512_sub_ps(u, _mm512_cvtepi32_ps(i));
                if (k == 1) {
                    S = _mm512_fmadd_ps(_mm512_permutex2var_ps(_mm512_loadu_ps(w[r].s1), i,
                                                               _mm512_loadu_ps(w[r].s1 + 16)),
                                        f,
                                        _mm512_permutex2var_ps(_mm512_loadu_ps(w[r].v1), i,
                                                               _mm512_loadu_ps(w[r].v1 + 16)));
                    break;
                }
                for (int j = 0; j < 8; j++) {
                    __m512 a = _mm512_permutex2var_ps(_mm512_loadu_ps(w[r].v[j]), i,
                                                      _mm512_loadu_ps(w[r].v[j] + 16)),
                           b = _mm512_permutex2var_ps(_mm512_loadu_ps(w[r].s[j]), i,
                                                      _mm512_loadu_ps(w[r].s[j] + 16));
                    a = _mm512_fmadd_ps(b, f, a);
                    P[j] = r ? _mm512_mul_ps(P[j], a) : a;
                }
            }
            if (k > 1)
                S = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(P[0], P[1]), _mm512_add_ps(P[2], P[3])),
                                  _mm512_add_ps(_mm512_add_ps(P[4], P[5]), _mm512_add_ps(P[6], P[7])));
            __m512 e = _mm512_fmadd_ps(hx, S, hy);
            if (ng) {
                __m512 ex = zero;
                for (int c = 0; c < ng; c++)
                    ex = _mm512_fmadd_ps(
                        _mm512_set1_ps(G[c].w),
                        _mm512_mul_ps(
                            look16(G[c].v1, G[c].s1, sum16(G[c].z1, G[c].x1, m, a0, a1, a2, a3, rep),
                                   vlo, vi, top),
                            look16(G[c].v2, G[c].s2, sum16(G[c].z2, G[c].x2, m, a0, a1, a2, a3, rep),
                                   vlo, vi, top)),
                        ex);
                e = _mm512_fmadd_ps(hg, ex, e);
            }
            __m512 a = _mm512_loadu_ps(A + m * 4), b = _mm512_loadu_ps(B + m * 4),
                   t = _mm512_add_ps(a, b);
            if (!cont) {
                a = _mm512_mul_ps(t, kp);
                b = _mm512_mul_ps(t, qp);
            }
            __m512 nA = _mm512_fmadd_ps(_mm512_mul_ps(a, kK), e, _mm512_mul_ps(b, rkR));
            if (nk) {
                __m512 sk = _mm512_set1_ps(-wk);
                for (int c = 0; c < nk; c++)
                    sk = _mm512_fmadd_ps(
                        _mm512_set1_ps(K[c].w),
                        _mm512_mul_ps(
                            look16(K[c].v1, K[c].s1, sum16(K[c].z1, K[c].x1, m, a0, a1, a2, a3, rep),
                                   vlo, vi, top),
                            look16(K[c].v2, K[c].s2, sum16(K[c].z2, K[c].x2, m, a0, a1, a2, a3, rep),
                                   vlo, vi, top)),
                        sk);
                nA = _mm512_fmadd_ps(_mm512_mul_ps(sk, _mm512_set1_ps(h[8])),
                                     _mm512_loadu_ps(Pv + m * 4), nA);
            }
            if (keep)
                _mm512_storeu_ps(Pv + m * 4, a);
            _mm512_storeu_ps(A + m * 4, nA);
            _mm512_storeu_ps(B + m * 4, _mm512_fmadd_ps(a, rqK, _mm512_mul_ps(b, rqR)));
        }
    }
#endif
#ifdef __ARM_NEON
    if (q == 4 && qq == 4 && w[0].x && k == 1 && (ng || nk || keep)) { // the same with guessed words
        const float32x4_t vlo = vdupq_n_f32(lo), vi = vdupq_n_f32(inv), top = vdupq_n_f32(NK - 1.001f),
                          hy = vdupq_n_f32(h[1]);
        const float hx = h[0], hr = h[2], kK = h[3], kR = h[4], kp = h[5];
        const int cont = h[6] > 0.5f;
        float pr[NK * 2], g1[MAXG][NK * 2], g2[MAXG][NK * 2], k1[MAXG][NK * 2], k2[MAXG][NK * 2];
        pairs(w[0].v1, w[0].s1, pr);
        for (int c = 0; c < ng; c++) {
            pairs(G[c].v1, G[c].s1, g1[c]);
            pairs(G[c].v2, G[c].s2, g2[c]);
        }
        for (int c = 0; c < nk; c++) {
            pairs(K[c].v1, K[c].s1, k1[c]);
            pairs(K[c].v2, K[c].s2, k2[c]);
        }
        for (; m < n; m++) {
            const int o = 4 * st[m];
            float32x4_t e = vfmaq_n_f32(
                hy, look4(pr, vaddq_f32(vdupq_n_f32(w[0].z[m]), vld1q_f32(w[0].x + o)), vlo, vi, top),
                hx);
            if (ng) {
                float32x4_t ex = vdupq_n_f32(0);
                for (int c = 0; c < ng; c++)
                    ex = vfmaq_n_f32(
                        ex,
                        vmulq_f32(
                            look4(g1[c], vaddq_f32(vdupq_n_f32(G[c].z1[m]), vld1q_f32(G[c].x1 + o)), vlo,
                                  vi, top),
                            look4(g2[c], vaddq_f32(vdupq_n_f32(G[c].z2[m]), vld1q_f32(G[c].x2 + o)), vlo,
                                  vi, top)),
                        G[c].w);
                e = vfmaq_n_f32(e, ex, h[7]);
            }
            float32x4_t a = vld1q_f32(A + 4 * m), b = vld1q_f32(B + 4 * m), t = vaddq_f32(a, b);
            if (!cont) {
                a = vmulq_n_f32(t, kp);
                b = vmulq_n_f32(t, 1 - kp);
            }
            float32x4_t nA = vfmaq_f32(vmulq_n_f32(b, hr * kR), vmulq_n_f32(a, kK), e);
            if (nk) {
                float32x4_t sk = vdupq_n_f32(-wk);
                for (int c = 0; c < nk; c++)
                    sk = vfmaq_n_f32(
                        sk,
                        vmulq_f32(
                            look4(k1[c], vaddq_f32(vdupq_n_f32(K[c].z1[m]), vld1q_f32(K[c].x1 + o)), vlo,
                                  vi, top),
                            look4(k2[c], vaddq_f32(vdupq_n_f32(K[c].z2[m]), vld1q_f32(K[c].x2 + o)), vlo,
                                  vi, top)),
                        K[c].w);
                nA = vfmaq_f32(nA, vmulq_n_f32(sk, h[8]), vld1q_f32(Pv + 4 * m));
            }
            if (keep)
                vst1q_f32(Pv + 4 * m, a);
            vst1q_f32(A + 4 * m, nA);
            vst1q_f32(B + 4 * m, vmlaq_n_f32(vmulq_n_f32(a, hr * (1 - kK)), b, hr * (1 - kR)));
        }
    } else if (q == 4 && qq == 4 && w[0].x && k == 1) {
        const float32x4_t vlo = vdupq_n_f32(lo), vi = vdupq_n_f32(inv), top = vdupq_n_f32(NK - 1.001f),
                          zero = vdupq_n_f32(0);
        const float hx = h[0], hr = h[2], kK = h[3], kR = h[4], kp = h[5];
        const float32x4_t hy = vdupq_n_f32(h[1]);
        const int cont = h[6] > 0.5f;
        float pr[NK * 2];
        for (int i = 0; i < NK; i++) {
            pr[2 * i] = w[0].v1[i];
            pr[2 * i + 1] = w[0].s1[i];
        }
        for (; m < n; m++) {
            float32x4_t u = vaddq_f32(vdupq_n_f32(w[0].z[m]), vld1q_f32(w[0].x + 4 * st[m]));
            u = vminq_f32(vmaxq_f32(vmulq_f32(vsubq_f32(u, vlo), vi), zero), top);
            int32x4_t i = vcvtq_s32_f32(u);
            float32x4_t f = vsubq_f32(u, vcvtq_f32_s32(i));
            float32x4_t g = vcombine_f32(vld1_f32(pr + 2 * vgetq_lane_s32(i, 0)),
                                         vld1_f32(pr + 2 * vgetq_lane_s32(i, 1))),
                        e = vcombine_f32(vld1_f32(pr + 2 * vgetq_lane_s32(i, 2)),
                                         vld1_f32(pr + 2 * vgetq_lane_s32(i, 3)));
            float32x4_t S = vfmaq_f32(vuzp1q_f32(g, e), vuzp2q_f32(g, e), f);
            float32x4_t a = vld1q_f32(A + 4 * m), b = vld1q_f32(B + 4 * m), t = vaddq_f32(a, b);
            if (!cont) {
                a = vmulq_n_f32(t, kp);
                b = vmulq_n_f32(t, 1 - kp);
            }
            vst1q_f32(A + 4 * m,
                      vfmaq_f32(vmulq_n_f32(b, hr * kR), vmulq_n_f32(a, kK), vfmaq_n_f32(hy, S, hx)));
            vst1q_f32(B + 4 * m, vmlaq_n_f32(vmulq_n_f32(a, hr * (1 - kK)), b, hr * (1 - kR)));
        }
    }
#endif
    plain(w, k, m, n, q, qq, st, lo, inv, h, A, B, G, ng, Pv, K, nk, wk, keep);
}

// children inherit their parent's projection plus the new contribution. Plain loads on purpose: gather
// instructions are microcoded (slow) on patched Intel cores
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize"), noinline))
#endif
static void move(const float *restrict z, const float *restrict x, float *restrict o,
                 const int *restrict pm, const int *restrict pa, int n) {
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        float a = z[pm[j]] + x[pa[j]], b = z[pm[j + 1]] + x[pa[j + 1]], c = z[pm[j + 2]] + x[pa[j + 2]],
              d = z[pm[j + 3]] + x[pa[j + 3]];
        o[j] = a;
        o[j + 1] = b;
        o[j + 2] = c;
        o[j + 3] = d;
    }
    for (; j < n; j++)
        o[j] = z[pm[j]] + x[pa[j]];
}

static void flush(float *A, float *B, float *P, float *c, int n) {
    for (int e = 0; e < n; e++) {
        float s = A[e] + B[e];
        s = s > 1e-30f ? s : 1e-30f;
        c[e] += logf(s);
        s = 1 / s;
        A[e] *= s;
        B[e] *= s;
        P[e] *= s;
    }
}

static void fill(Guess *g, int i_, float wt, int NR, const float *z, size_t M, const float *const *xs,
                 const float *GT) {
    int r = NR + 2 * i_;
    g->z1 = z + (size_t)r * M;
    g->z2 = z + (size_t)(r + 1) * M;
    g->x1 = xs ? xs[r] : 0;
    g->x2 = xs ? xs[r + 1] : 0;
    g->w = wt;
    const float *t1 = GT + (size_t)(2 * i_) * NK, *t2 = t1 + NK;
    for (int i = 0; i < NK; i++) {
        g->v1[i] = t1[i];
        g->v2[i] = t2[i];
        g->s1[i] = i + 1 < NK ? t1[i + 1] - t1[i] : 0;
        g->s2[i] = i + 1 < NK ? t2[i + 1] - t2[i] : 0;
    }
}
// For each extension, xs[r] points to the contribution of row r at this step.
static void scores(int N, const int *off, int n, int q, int qq, const int *st, float lo, float inv,
                   const float *W, const float *H, const float *hm, const float *z, size_t M,
                   const float *const *xs, Row *w, float *A, float *B, float *c, int NR, const int *gof,
                   const float *gw, const float *GT, const int *sof, const float *sw, int NG, float *P) {
    Guess G[MAXG], K[MAXG];
    int tot = n * qq;
    for (int e = 0; e < tot; e++) {
        A[e] = 1;
        B[e] = 0;
        c[e] = 0;
        P[e] = 0;
    }
    for (int t = 0; t < N; t++) {
        int k = 1 + off[t + 1] - off[t];
        prep(&w[0], W + (size_t)t * 8 * NK, k == 1);
        w[0].z = z + (size_t)t * M;
        w[0].x = xs ? xs[t] : 0;
        for (int i = 1; i < k; i++) {
            int r = off[t] + i - 1;
            prep(&w[i], H + (size_t)r * 8 * NK, 0);
            w[i].z = z + (size_t)(N + r) * M;
            w[i].x = xs ? xs[N + r] : 0;
        }
        int ng = 0;
        if (gof && hm[9 * (size_t)t + 7] > 0)
            for (int c_ = gof[t]; c_ < gof[t + 1] && ng < MAXG; c_++, ng++)
                fill(&G[ng], c_, gw[c_], NR, z, M, xs, GT);
        int nk = 0;
        float wk = 0;
        if (sof && hm[9 * (size_t)t + 8] > 0)
            for (int c_ = sof[t]; c_ < sof[t + 1] && nk < MAXG; c_++, nk++) {
                fill(&K[nk], NG + c_, sw[c_], NR, z, M, xs, GT);
                wk += sw[c_];
            }
        int keep = sof && t + 1 < N && hm[9 * (size_t)(t + 1) + 8] > 0 && sof[t + 2] > sof[t + 1];
        token(w, k, n, q, qq, st, lo, inv, hm + 9 * (size_t)t, A, B, G, ng, P, K, nk, wk, keep);
        if ((t & 7) == 7 || t == N - 1)
            flush(A, B, P, c, tot);
    }
}

// Record partial paths at each join in forward order.
int beam(int N, int R, int NG, int NS, int L, int D, int q, int Q, int M, const float *x, const int *off,
         float lo, float inv, const int *grp, const float *W, const float *H, const float *hm,
         const int *gof, const float *gw, const int *sof, const float *sw, const float *GT, int dir,
         const int *perm, int *paths, float *metric, int nj, const int *join, int *jn, float *jz,
         int *jp, float *jm) {
    int A = q * Q, T = N + R + 2 * (NG + NS), n = 1;
    size_t MM = M;
    float *z = calloc(MM * T, 4), *y = malloc(MM * T * 4), *c = malloc(MM * q * 4),
          *k = malloc(MM * q * 4), *acA = malloc(MM * q * 4), *acB = malloc(MM * q * 4),
          *acP = malloc(MM * q * 4), *buf = dir ? malloc((size_t)T * A * 4) : 0;
    int *st = calloc(M, 4), *s2 = malloc(MM * 4), *par = malloc(MM * L * 4), *tr = malloc(MM * L * 4),
        *pick = malloc(MM * 4);
    const float **xs = malloc(sizeof(float *) * T);
    Row *w = malloc(sizeof(Row) * 64);
    if (!z || !y || !c || !k || !acA || !acB || !acP || (dir && !buf) || !st || !s2 || !par || !tr ||
        !pick || !w || !xs)
        return -1;
    for (int l = 0; l < L; l++) {
        int qq = l < D ? q : 1, fl = dir ? L - 1 - l : l;
        const float *Wg = W + (size_t)grp[l] * N * 8 * NK, *Hg = H + (size_t)grp[l] * R * 8 * NK;
        for (int r = 0; r < T; r++) {
            const float *a = x + ((size_t)r * L + fl) * A;
            if (dir) {
                float *b = buf + (size_t)r * A;
                for (int i = 0; i < A; i++)
                    b[i] = a[perm[i]];
                xs[r] = b;
            } else
                xs[r] = a;
        }
        scores(N, off, n, q, qq, st, lo, inv, Wg, Hg, hm, z, MM, xs, w, acA, acB, c, N + R, NG ? gof : 0,
               gw, GT + (size_t)grp[l] * 2 * (NG + NS) * NK, NS ? sof : 0, sw, NG, acP);
        int tot = n * qq, keep = tot < M ? tot : M, h = 0;
        if (tot > M) {
            memcpy(k, c, (size_t)tot * 4);
            float th = kth(k, tot, M - 1);
            for (int i = 0; i < tot && h < M; i++)
                if (c[i] > th)
                    pick[h++] = i;
            for (int i = 0; i < tot && h < M; i++)
                if (c[i] == th)
                    pick[h++] = i;
        } else
            for (; h < tot; h++)
                pick[h] = h;
        for (int j = 0; j < keep; j++) {
            int m = pick[j] / qq, d = pick[j] % qq, a = q * st[m] + d;
            par[(size_t)l * M + j] = m;
            tr[(size_t)l * M + j] = a;
            s2[j] = a % Q;
            metric[j] = c[pick[j]];
        }
        const int *pm = par + (size_t)l * M, *pa = tr + (size_t)l * M;
        for (int r = 0; r < T; r++)
            move(z + (size_t)r * MM, xs[r], y + (size_t)r * MM, pm, pa, keep);
        float *t = z;
        z = y;
        y = t;
        int *u = st;
        st = s2;
        s2 = u;
        n = keep;
        // survivors after l + 1 steps, for joining a forward and a backward search: projections
        // jz[q][row][M], forward transitions jp[q][M][L], metrics
        for (int q_ = 0; q_ < nj; q_++)
            if (l + 1 == join[q_]) {
                jn[q_] = n;
                for (int r = 0; r < T; r++)
                    memcpy(jz + ((size_t)q_ * T + r) * M, z + (size_t)r * MM, (size_t)n * 4);
                for (int j = 0; j < n; j++) {
                    int m = j;
                    jm[(size_t)q_ * M + j] = metric[j];
                    for (int k_ = l; k_ >= 0; k_--) {
                        int a = tr[(size_t)k_ * M + m];
                        jp[((size_t)q_ * M + j) * L + (dir ? L - 1 - k_ : k_)] = dir ? perm[a] : a;
                        m = par[(size_t)k_ * M + m];
                    }
                }
            }
    }
    for (int j = 0; j < n; j++) {
        int m = j;
        for (int l = L - 1; l >= 0; l--) {
            int a = tr[(size_t)l * M + m];
            paths[(size_t)j * L + (dir ? L - 1 - l : l)] = dir ? perm[a] : a;
            m = par[(size_t)l * M + m];
        }
    }
    free(z);
    free(y);
    free(c);
    free(k);
    free(acA);
    free(acB);
    free(acP);
    free(buf);
    free(st);
    free(s2);
    free(par);
    free(tr);
    free(pick);
    free(w);
    free(xs);
    return n;
}

// Compute the pair ratios once for all four chains.
void ratios(int N, int R, int nc, const int *off, float lo, float inv, const float *W, const float *H,
            const float *z, float *S) {
    Row *w = malloc(sizeof(Row) * 64);
    int *st = calloc(nc, 4);
    const float id[9] = {1, 0, 1, 1, 1, 1, 1, 0, 0};
    float *B = malloc(4 * (size_t)nc);
    for (int t = 0; t < N; t++) {
        int k = 1 + off[t + 1] - off[t];
        prep(&w[0], W + (size_t)t * 8 * NK, k == 1);
        w[0].z = z + (size_t)t * nc;
        w[0].x = 0;
        for (int i = 1; i < k; i++) {
            int r = off[t] + i - 1;
            prep(&w[i], H + (size_t)r * 8 * NK, 0);
            w[i].z = z + (size_t)(N + r) * nc;
            w[i].x = 0;
        }
        float *a = S + (size_t)t * nc;
        for (int c = 0; c < nc; c++) {
            a[c] = 1;
            B[c] = 0;
        }
        plain(w, k, 0, nc, 1, 1, st, lo, inv, id, a, B, 0, 0, 0, 0, 0, 0, 0);
    }
    free(w);
    free(st);
    free(B);
}

// Sum the products of the pair ratios weighted by missing-word probabilities.
void guessed(int N, int NR, int nc, const int *gof, const float *gw, const float *GT, float lo,
             float inv, const float *z, float *X) {
    memset(X, 0, sizeof(float) * (size_t)N * nc);
    float s1[NK], s2[NK];
    for (int t = 0; t < N; t++)
        for (int g = gof[t]; g < gof[t + 1]; g++) {
            const float *t1 = GT + (size_t)(2 * g) * NK, *t2 = t1 + NK,
                        *z1 = z + (size_t)(NR + 2 * g) * nc, *z2 = z1 + nc;
            float *o = X + (size_t)t * nc;
            for (int i = 0; i < NK; i++) {
                s1[i] = i + 1 < NK ? t1[i + 1] - t1[i] : 0;
                s2[i] = i + 1 < NK ? t2[i + 1] - t2[i] : 0;
            }
            for (int c = 0; c < nc; c++)
                o[c] += gw[g] * look(t1, s1, z1[c], lo, inv) * look(t2, s2, z2[c], lo, inv);
        }
}

// Xs holds the correction for replacement and insertion after each affected token.
void chain(int N, int nc, int ne, const float *S, const float *X, const float *Xs, const float *hm,
           float *out) {
    float *A = malloc(4 * (size_t)nc), *B = malloc(4 * (size_t)nc), *P = malloc(4 * (size_t)nc);
    for (int e = 0; e < ne; e++) {
        float *o = out + (size_t)e * nc;
        for (int c = 0; c < nc; c++) {
            A[c] = 1;
            B[c] = 0;
            o[c] = 0;
            P[c] = 0;
        }
        for (int t = 0; t < N; t++) {
            const float *h = hm + ((size_t)e * N + t) * 9, *s = S + (size_t)t * nc,
                        *xg = X + (size_t)t * nc, *xs = Xs + (size_t)t * nc;
            const float hg = h[7], hs = h[8], x = h[0], y = h[1], r = h[2], kK = h[3], kR = h[4],
                        kp = h[5];
            const int cont = h[6] > 0.5f;
            for (int c = 0; c < nc; c++) {
                float a = A[c], b = B[c], u = a + b, p = P[c];
                if (!cont) {
                    a = u * kp;
                    b = u * (1 - kp);
                }
                P[c] = a;
                A[c] = a * (x * s[c] + y + hg * xg[c]) * kK + b * r * kR + hs * p * xs[c];
                B[c] = r * (a * (1 - kK) + b * (1 - kR));
            }
            if ((t & 7) == 7 || t == N - 1)
                for (int c = 0; c < nc; c++) {
                    float u = A[c] + B[c];
                    u = u > 1e-30f ? u : 1e-30f;
                    o[c] += logf(u);
                    u = 1 / u;
                    A[c] *= u;
                    B[c] *= u;
                    P[c] *= u;
                }
        }
    }
    free(A);
    free(B);
    free(P);
}

// List Viterbi returns the top J paths of the additive metric in descending order.
// The final L-D symbols return the trellis to state zero.
int lva(int q, int Q, int L, int D, int J, const float *S, int *paths, float *scores) {
    float *M = malloc(sizeof(float) * Q * (size_t)J), *N = malloc(sizeof(float) * Q * (size_t)J);
    int *cm = calloc(Q, sizeof(int)), *cn = calloc(Q, sizeof(int));
    unsigned short *bp = malloc(sizeof(short) * L * (size_t)Q * J);
    int ok = M && N && bp && cm && cn, R = 0;
    if (ok) {
        M[0] = 0;
        cm[0] = 1;
        for (int l = 0; l < L; l++) {
            const float *B = S + (size_t)l * q * Q;
            for (int s = 0; s < Q; s++) {
                int d = s % q;
                cn[s] = 0;
                if (l >= D && d)
                    continue;
                const float *h[16];
                int c[16], i0[16], n = 0;
                float b[16];
                unsigned short *o = bp + ((size_t)l * Q + s) * J;
                float *out = N + (size_t)s * J;
                int k = 0;
                for (int i = 0; i < q; i++) {
                    int p = i * (Q / q) + s / q;
                    if (cm[p]) {
                        h[n] = M + (size_t)p * J;
                        c[n] = cm[p];
                        b[n] = B[q * p + d];
                        i0[n] = i * J;
                        n++;
                    }
                }
                int pos[16] = {0};
                while (k < J && n) {
                    int w = 0;
                    float best = h[0][pos[0]] + b[0];
                    for (int i = 1; i < n; i++) {
                        float v = h[i][pos[i]] + b[i];
                        if (v > best) {
                            best = v;
                            w = i;
                        }
                    }
                    out[k] = best;
                    o[k++] = (unsigned short)(i0[w] + pos[w]);
                    if (++pos[w] == c[w]) {
                        n--;
                        h[w] = h[n];
                        c[w] = c[n];
                        b[w] = b[n];
                        i0[w] = i0[n];
                        pos[w] = pos[n];
                    }
                }
                cn[s] = k;
            }
            float *t = M;
            M = N;
            N = t;
            int *u = cm;
            cm = cn;
            cn = u;
        }
        R = cm[0];
        for (int j = 0; j < R; j++) {
            scores[j] = M[j];
            int s = 0, r = j;
            for (int l = L - 1; l >= 0; l--) {
                int v = bp[((size_t)l * Q + s) * J + r], p = (v / J) * (Q / q) + s / q;
                paths[(size_t)j * L + l] = q * p + s % q;
                s = p;
                r = v % J;
            }
        }
    }
    free(M);
    free(N);
    free(cm);
    free(cn);
    free(bp);
    return ok ? R : -1;
}

// At both possible gaps, normalize f(v | l) P(r | v) over all candidate words v.
// The mixture f combines the language model and smoothed bigram probabilities.
#include <stdint.h>
static double top(const float *f, const float *h, int V, int K, int *w, float *val) {
    double tot = 0;
    float low = 0;
    for (int k = 0; k < K; k++) {
        w[k] = 0;
        val[k] = 0;
    }
    for (int a = 0; a < V; a += 256) {
        int e = a + 256 < V ? a + 256 : V;
        float s = 0, m = 0;
        for (int v = a; v < e; v++) {
            float x = f[v] * h[v];
            s += x;
            m = x > m ? x : m;
        }
        tot += s;
        if (m > low)
            for (int v = a; v < e; v++) {
                float x = f[v] * h[v];
                if (x > low) {
                    int k = K - 1;
                    while (k > 0 && val[k - 1] < x) {
                        val[k] = val[k - 1];
                        w[k] = w[k - 1];
                        k--;
                    }
                    val[k] = x;
                    w[k] = v;
                    low = val[K - 1];
                }
            }
    }
    return tot;
}
void guess(int n, const int64_t *tok, int V, int P, const float *q, const int64_t *first,
           const float *share, const float *p1, const float *iu, float lam, float M2, const int64_t *ra,
           const int64_t *b, const double *c, const int64_t *rb, const int64_t *oa, const double *oc,
           int K, float *tot, int *W, float *pi, float *f, float *h, float *direct) {
    float *buf = malloc(3 * sizeof(float) * V), *F1 = buf, *F2 = buf + V, *H = buf + 2 * V;
    memset(tot, 0, 8L * n);
    memset(direct, 0, 8L * n);
    memset(W, 0, 8L * n * K);
    memset(pi, 0, 8L * n * K);
    memset(f, 0, 8L * n * K);
    memset(h, 0, 8L * n * K);
    for (int j = 1; j < n; j++) {
        float *t = F2;
        F2 = F1;
        F1 = t;
        int64_t l = tok[j - 1], r = tok[j];
        const float *Q = q + (long)(j - 1) * P;
        float u = (1 - lam) * iu[l], g = u * M2; // F1: after token j - 1, F2: after token j - 2
        if (lam > 0)
            for (int v = 0; v < V; v++)
                F1[v] = lam * Q[first[v]] * share[v] + g * p1[v];
        else
            for (int v = 0; v < V; v++)
                F1[v] = g * p1[v];
        for (int64_t i = ra[l]; i < ra[l + 1]; i++)
            if (b[i] < V)
                F1[b[i]] += u * (float)c[i];
        float s = M2 * p1[r];
        for (int v = 0; v < V; v++)
            H[v] = s * iu[v];
        for (int64_t i = rb[r]; i < rb[r + 1]; i++)
            if (oa[i] < V)
                H[oa[i]] += (float)oc[i] * iu[oa[i]];
        for (int k = 0; k < 2 && j - 1 - k >= 0; k++) {
            const float *F = k ? F2 : F1;
            int *w = W + (2L * j + k) * K;
            float *p = pi + (2L * j + k) * K, *a = f + (2L * j + k) * K, *d = h + (2L * j + k) * K;
            double z = top(F, H, V, K, w, p);
            tot[2 * j + k] = z;
            direct[2 * j + k] = r < V ? F[r] : 1e-9f;
            for (int i = 0; i < K; i++) {
                a[i] = p[i] > 0 ? F[w[i]] : 0;
                d[i] = p[i] > 0 ? H[w[i]] : 0;
                p[i] = z > 0 ? p[i] / z : 0;
            }
        }
    }
    free(buf);
}
