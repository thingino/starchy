// Portable kernels: int8 matmul and attention in plain C, the same integers as every backend.
// An instruction-set file (kern.h) takes over the parts it accelerates.
#include "kern.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

uint64_t tv_time_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000u + ts.tv_nsec / 1000;
}

void *tv_alloc(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 16, n + 64)) {
        fprintf(stderr, "tv: out of memory (%zu bytes)\n", n);
        abort();
    }
    return p;
}

void tv_free(void *p) { free(p); }

#ifndef KERN_ISA_ALL
static const tv_attn_ops attn_ops;
#endif

void tv_kernels_init(void) {
#ifdef KERN_ISA_ALL
    tv_attn_fast = kern_isa_attn();
#else
    tv_attn_fast = kern_isa_attn() ? kern_isa_attn() : &attn_ops;
#endif
    kern_isa_init();
}

int tv_paired_single(void) { return kern_isa_paired_single(); }

TV_COLD int tv_linear_prepare(tv_linear *L) {
    int N4 = (L->N + 3) & ~3, K = L->K;
    kern_linear *B = tv_alloc(sizeof *B);
    int8_t *w = tv_alloc((size_t)N4 * K);
    memset(w, 0, (size_t)N4 * K);
    for (int n = 0; n < L->N; n++) {
        const int8_t *src = L->wq + (size_t)(n / 16) * K * 16 + n % 16;
        for (int k = 0; k < K; k++) w[(size_t)n * K + k] = src[k * 16];
    }
    B->scale = tv_alloc((size_t)N4 * sizeof(float));
    for (int n = 0; n < N4; n++) B->scale[n] = n < L->N ? L->in_scale * L->ws[n] : 0.0f;
    B->w = w;
    B->run = 0;
    B->nib = 0;
    B->wsum = NULL;
    B->isa = 0;
    if (kern_isa_linear_prepare(L, B, w)) {
        B->isa = 1;
        L->backend = B;
        return 0;
    }
#ifdef KERN_ISA_ALL
    return -1;
#else
    if (K > 1024) return -1;        // the float sums below are exact only up to K = 1024
    // plain C: 4 rows interleaved per k, [N4/4][K][4], so the 4x4 kernel reads one stream
    B->nib = K % 16 == 0;
    for (size_t i = 0; i < (size_t)N4 * K && B->nib; i++) B->nib = w[i] >= -7 && w[i] <= 7;
    B->wsum = NULL;
    if (B->nib) {
        B->wsum = tv_alloc((size_t)N4 * sizeof(int32_t));
        for (int n = 0; n < N4; n++) {
            int32_t sw = 0;
            for (int k = 0; k < K; k++) sw += w[(size_t)n * K + k];
            B->wsum[n] = sw;
        }
    }
    int8_t *wi = tv_alloc((size_t)N4 * K);
    for (int n = 0; n < N4; n++)
        for (int k = 0; k < K; k++) wi[(size_t)(n / 4) * 4 * K + (size_t)k * 4 + n % 4] = (int8_t)(w[(size_t)n * K + k] + (B->nib ? 8 : 0));
    tv_free(w);
    B->w = wi;
    L->backend = B;
    return 0;
#endif
}

void tv_linear_release(tv_linear *L) {
    kern_linear *B = L->backend;
    if (!B) return;
    tv_free(B->w); tv_free(B->scale); tv_free(B->wsum);
    tv_free(B);
    L->backend = NULL;
}

#ifndef KERN_ISA_ALL
static void dot_1x4(const int8_t *x, const int8_t *w, int K, int32_t *y) {
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const int8_t *w0 = w, *w1 = w + K, *w2 = w + 2 * K, *w3 = w + 3 * K;
    for (int k = 0; k < K; k++) {
        int32_t a = x[k];
        s0 += a * w0[k]; s1 += a * w1[k]; s2 += a * w2[k]; s3 += a * w3[k];
    }
    y[0] = s0; y[1] = s1; y[2] = s2; y[3] = s3;
}

static int32_t dot1(const int8_t *x, const int8_t *w, int K) {
    int32_t s = 0;
    for (int k = 0; k < K; k++) s += x[k] * w[k];
    return s;
}

// Plain C (T21/T23: no SIMD). The XBurst1's integer multiply costs 4-7 cycles per
// multiply-add while madd.s sustains about 3, so the int8 products are summed in float: every
// product of two int8 is exact and every sum stays below 2^24 (K <= 640: 640 * 127 * 128 < 2^24),
// so the float sums are the exact integers, fused multiply-add or not.
#ifndef MM_TCHUNK
#define MM_TCHUNK 128               // rows converted to float at a time (128 x 640 x 4 = 320 KB at most)
#endif
#ifndef MM_WBLOCK
#define MM_WBLOCK 2048              // weights converted per block: 8 KB of floats stays in L1
#endif

static inline void mm4x4_f(const float *x0, const float *x1, const float *x2, const float *x3, const float *w, int K,
                           float *a) {
    float a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0;
    float a20 = 0, a21 = 0, a22 = 0, a23 = 0, a30 = 0, a31 = 0, a32 = 0, a33 = 0;
    for (int k = 0; k < K; k++, w += 4) {
        const float r0 = w[0], r1 = w[1], r2 = w[2], r3 = w[3];
        float p = x0[k];
        a00 += p * r0; a01 += p * r1; a02 += p * r2; a03 += p * r3;
        p = x1[k];
        a10 += p * r0; a11 += p * r1; a12 += p * r2; a13 += p * r3;
        p = x2[k];
        a20 += p * r0; a21 += p * r1; a22 += p * r2; a23 += p * r3;
        p = x3[k];
        a30 += p * r0; a31 += p * r1; a32 += p * r2; a33 += p * r3;
    }
    a[0] = a00; a[1] = a01; a[2] = a02; a[3] = a03; a[4] = a10; a[5] = a11; a[6] = a12; a[7] = a13;
    a[8] = a20; a[9] = a21; a[10] = a22; a[11] = a23; a[12] = a30; a[13] = a31; a[14] = a32; a[15] = a33;
}

// 4-bit layers (nib): the integer unit runs beside the FPU. Weights are stored as w + 8 (1..15)
// and two rows packed as (x0 + 128) | (x1 + 128) << 16, so one 32-bit multiply gives both rows'
// products in 16-bit halves; 16 steps fit a half (16 * 255 * 15 < 2^16) before they are added
// out, and sum(x w) = raw - 8 sum(x) - 128 sum(w) - 1024 K exactly. mm_mix computes 4 outputs in
// float and the next 4 packed, interleaved: 1.8 ns per multiply-add on a T23 against 2.3 float alone.
static inline void mm_mix(const float *x0, const float *x1, const float *x2, const float *x3, const float *wf,
                          const uint32_t *p01, const uint32_t *p23, const uint8_t *wu, int K, float *a, uint32_t *lo, uint32_t *hi) {
    float a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0;
    float a20 = 0, a21 = 0, a22 = 0, a23 = 0, a30 = 0, a31 = 0, a32 = 0, a33 = 0;
    uint32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0, h0 = 0, h1 = 0, h2 = 0, h3 = 0, m0 = 0, m1 = 0, m2 = 0, m3 = 0, n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    for (int k0 = 0; k0 < K; k0 += 16) {
        uint32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0, d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        for (int k = k0; k < k0 + 16; k++) {
            const float r0 = wf[4 * k], r1 = wf[4 * k + 1], r2 = wf[4 * k + 2], r3 = wf[4 * k + 3];
            const uint32_t p = p01[k], q = p23[k];
            const uint32_t u0 = wu[4 * k], u1 = wu[4 * k + 1], u2 = wu[4 * k + 2], u3 = wu[4 * k + 3];
            float f = x0[k]; a00 += f * r0; c0 += p * u0; a01 += f * r1; c1 += p * u1; a02 += f * r2; c2 += p * u2; a03 += f * r3; c3 += p * u3;
            f = x1[k]; a10 += f * r0; d0 += q * u0; a11 += f * r1; d1 += q * u1; a12 += f * r2; d2 += q * u2; a13 += f * r3; d3 += q * u3;
            f = x2[k]; a20 += f * r0; a21 += f * r1; a22 += f * r2; a23 += f * r3;
            f = x3[k]; a30 += f * r0; a31 += f * r1; a32 += f * r2; a33 += f * r3;
        }
        l0 += c0 & 0xFFFF; h0 += c0 >> 16; l1 += c1 & 0xFFFF; h1 += c1 >> 16; l2 += c2 & 0xFFFF; h2 += c2 >> 16; l3 += c3 & 0xFFFF; h3 += c3 >> 16;
        m0 += d0 & 0xFFFF; n0 += d0 >> 16; m1 += d1 & 0xFFFF; n1 += d1 >> 16; m2 += d2 & 0xFFFF; n2 += d2 >> 16; m3 += d3 & 0xFFFF; n3 += d3 >> 16;
    }
    a[0] = a00; a[1] = a01; a[2] = a02; a[3] = a03; a[4] = a10; a[5] = a11; a[6] = a12; a[7] = a13;
    a[8] = a20; a[9] = a21; a[10] = a22; a[11] = a23; a[12] = a30; a[13] = a31; a[14] = a32; a[15] = a33;
    lo[0] = l0; lo[1] = l1; lo[2] = l2; lo[3] = l3; hi[0] = h0; hi[1] = h1; hi[2] = h2; hi[3] = h3;
    lo[4] = m0; lo[5] = m1; lo[6] = m2; lo[7] = m3; hi[4] = n0; hi[5] = n1; hi[6] = n2; hi[7] = n3;
}

#endif

long tv_linear_run(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e) {
    const kern_linear *B = L->backend;
#ifdef KERN_ISA_ALL
    (void)B;
    return kern_isa_linear_run(L, x, T, out, e);
#else
    if (B->isa) return kern_isa_linear_run(L, x, T, out, e);
    const int K = L->K, N = L->N, N4 = (N + 3) & ~3, nib = B->nib;
    float v[32];
    int Nb = (MM_WBLOCK / K) & ~7;
    Nb = Nb < 8 ? 8 : Nb;
    const int tc = T < MM_TCHUNK ? T : MM_TCHUNK;
    float *xf = tv_alloc((size_t)tc * K * sizeof(float)), *wf = tv_alloc((size_t)Nb * K * sizeof(float)), a[16];
    uint32_t *xp = nib ? tv_alloc((size_t)((tc + 1) / 2 + 2) * K * sizeof(uint32_t)) : NULL, lo[8], hi[8];
    int32_t sx[MM_TCHUNK + 4];
    for (int t0 = 0; t0 < T; t0 += MM_TCHUNK) {
        const int t1 = t0 + MM_TCHUNK < T ? t0 + MM_TCHUNK : T;
        for (size_t i = 0; i < (size_t)(t1 - t0) * K; i++) xf[i] = x[(size_t)t0 * K + i];
        if (nib) {
            const int pairs = (t1 - t0 + 1) / 2;
            memset(xp + (size_t)pairs * K, 0, (size_t)2 * K * sizeof(uint32_t));   // pairs past the chunk: ignored rows
            for (int r = 0; r < t1 - t0; r++) {
                const int8_t *xr = x + (size_t)(t0 + r) * K;
                uint32_t *pr = xp + (size_t)(r / 2) * K;
                int32_t s = 0;
                if (r % 2 == 0) {
                    for (int k = 0; k < K; k++) { pr[k] = (uint32_t)(xr[k] + 128); s += xr[k]; }
                } else {
                    for (int k = 0; k < K; k++) { pr[k] |= (uint32_t)(xr[k] + 128) << 16; s += xr[k]; }
                }
                sx[r] = s;
            }
            for (int r = t1 - t0; r < t1 - t0 + 4; r++) sx[r] = 0;
        }
        for (int n0 = 0; n0 < N4; n0 += Nb) {
            const int n1 = n0 + Nb < N4 ? n0 + Nb : N4;
            const int8_t *wb = B->w + (size_t)n0 * K;
            if (nib) for (size_t i = 0; i < (size_t)(n1 - n0) * K; i++) wf[i] = wb[i] - 8;
            else for (size_t i = 0; i < (size_t)(n1 - n0) * K; i++) wf[i] = wb[i];
            for (int t = t0; t < t1; t += 4) {
                const int rows = t1 - t < 4 ? t1 - t : 4;
                const float *xr[4];
                for (int r = 0; r < 4; r++) xr[r] = xf + (size_t)(t - t0 + (r < rows ? r : rows - 1)) * K;
                int n = n0;
                if (nib)
                    for (; n + 8 <= n1; n += 8) {
                        const uint32_t *p01 = xp + (size_t)((t - t0) / 2) * K;
                        mm_mix(xr[0], xr[1], xr[2], xr[3], wf + (size_t)(n - n0) * K, p01, p01 + K, (const uint8_t *)B->w + (size_t)(n + 4) * K, K, a, lo, hi);
                        const int cols = N - n < 8 ? N - n : 8;
                        for (int r = 0; r < 4; r++) {
                            const uint32_t *raw = (r % 2 ? hi : lo) + (r / 2) * 4;
                            const int32_t off = 8 * sx[t - t0 + r] + 1024 * K;
                            for (int j = 0; j < 4; j++) {
                                v[r * 8 + j] = a[r * 4 + j];
                                v[r * 8 + 4 + j] = (float)((int32_t)raw[j] - off - 128 * B->wsum[n + 4 + j]);
                            }
                        }
                        epi_tile(e, out, (size_t)t * N + n, N, v, B->scale + n, L->bias + n, rows, cols);
                    }
                for (; n < n1; n += 4) {
                    mm4x4_f(xr[0], xr[1], xr[2], xr[3], wf + (size_t)(n - n0) * K, K, a);
                    for (int r = 0; r < 4; r++)
                        for (int j = 0; j < 4; j++) v[r * 8 + j] = a[r * 4 + j];
                    epi_tile(e, out, (size_t)t * N + n, N, v, B->scale + n, L->bias + n, rows, N - n < 4 ? N - n : 4);
                }
            }
        }
    }
    tv_free(xf); tv_free(wf); tv_free(xp);
    return 0;
#endif
}

// ---------------------------------------------------------------- attention
#ifndef KERN_ISA_ALL
// Plain C (T21/T23, no SIMD). In float for the same reason as the matmul: a score sums
// head_dim <= 64 products of two int8 (< 2^24), and a weighted sum is exact while its weights
// (<= 127) times |v| (<= 128) total below 2^24, so with fewer than 1024 non-zero weights; a query
// with more takes an integer loop. Keys and values stay int8 (16 KB a head at 513 frames: as float
// they spill the 16 KB L1 and the 64 KB L2) and are converted to float a tile of positions at a
// time, each tile used by all the call's queries while it is in L1.
#define ATT_PT 32                   // positions per tile: 4 KB of floats at head_dim 32
#define ps_dot_4x2 kern_isa_dot_4x2
#define ps_wv16 kern_isa_wv16

static void attn_head_plain(const kern_attn *a, int h, const int8_t *q, int q_stride, int rows, const uint8_t *lut, int lim,
                            int32_t *acc, int acc_stride, int32_t *sum) {
    const int hd = a->hd, T = a->T;
    const int8_t *kh = a->kr + (size_t)h * T * hd, *vh = a->vr + (size_t)h * T * hd;
    int32_t *sc = a->sc;
    float qf[ATT_TILE][TV_HEAD_DIM_MAX] __attribute__((aligned(8))), tf[ATT_PT][TV_HEAD_DIM_MAX] __attribute__((aligned(8)));
    float ac[ATT_TILE][TV_HEAD_DIM_MAX] __attribute__((aligned(8)));
    const int ps = kern_isa_paired_single() && hd % 16 == 0;    // paired single (mips_ps.c)
    int32_t nz[ATT_TILE], cur[ATT_TILE];
    const uint64_t tq = tv_prof_time();
    for (int r = 0; r < rows; r++)
        for (int d = 0; d < hd; d++) qf[r][d] = q[(size_t)r * q_stride + h * hd + d];
    // scores: 4 queries x 2 positions per inner step
    for (int u0 = 0; u0 < T; u0 += ATT_PT) {
        const int un = T - u0 < ATT_PT ? T - u0 : ATT_PT;
        for (int u = 0; u < un; u++)
            for (int d = 0; d < hd; d++) tf[u][d] = kh[(size_t)(u0 + u) * hd + d];
        for (int r0 = 0; r0 < rows; r0 += 4) {
            const int nq = rows - r0 < 4 ? rows - r0 : 4;
            const float *q0 = qf[r0], *q1 = qf[r0 + (nq > 1)], *q2 = qf[r0 + (nq > 2) * 2], *q3 = qf[r0 + (nq > 3) * 3];
            int32_t *o0 = sc + (size_t)r0 * T + u0, *o1 = sc + (size_t)(r0 + (nq > 1)) * T + u0;
            int32_t *o2 = sc + (size_t)(r0 + (nq > 2) * 2) * T + u0, *o3 = sc + (size_t)(r0 + (nq > 3) * 3) * T + u0;
            int u = 0;
            if (ps)
                for (; u + 2 <= un; u += 2) {
                    float o[16] __attribute__((aligned(8)));
                    ps_dot_4x2(q0, q1, q2, q3, tf[u], tf[u + 1], hd / 2, o);
                    o3[u] = (int32_t)(o[12] + o[13]); o3[u + 1] = (int32_t)(o[14] + o[15]);
                    o2[u] = (int32_t)(o[8] + o[9]); o2[u + 1] = (int32_t)(o[10] + o[11]);
                    o1[u] = (int32_t)(o[4] + o[5]); o1[u + 1] = (int32_t)(o[6] + o[7]);
                    o0[u] = (int32_t)(o[0] + o[1]); o0[u + 1] = (int32_t)(o[2] + o[3]);
                }
            for (; u + 2 <= un; u += 2) {
                const float *k0 = tf[u], *k1 = tf[u + 1];
                float s00 = 0, s01 = 0, s10 = 0, s11 = 0, s20 = 0, s21 = 0, s30 = 0, s31 = 0;
                for (int d = 0; d < hd; d++) {
                    const float c0 = k0[d], c1 = k1[d];
                    float v = q0[d];
                    s00 += v * c0; s01 += v * c1;
                    v = q1[d]; s10 += v * c0; s11 += v * c1;
                    v = q2[d]; s20 += v * c0; s21 += v * c1;
                    v = q3[d]; s30 += v * c0; s31 += v * c1;
                }
                // a query repeated to fill the group writes the same values twice
                o3[u] = (int32_t)s30; o3[u + 1] = (int32_t)s31; o2[u] = (int32_t)s20; o2[u + 1] = (int32_t)s21;
                o1[u] = (int32_t)s10; o1[u + 1] = (int32_t)s11; o0[u] = (int32_t)s00; o0[u + 1] = (int32_t)s01;
            }
            for (; u < un; u++) {
                const float *k0 = tf[u];
                float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (int d = 0; d < hd; d++) { s0 += q0[d] * k0[d]; s1 += q1[d] * k0[d]; s2 += q2[d] * k0[d]; s3 += q3[d] * k0[d]; }
                o3[u] = (int32_t)s3; o2[u] = (int32_t)s2; o1[u] = (int32_t)s1; o0[u] = (int32_t)s0;
            }
        }
    }
    const uint64_t tp = tv_prof_time();
    tv_prof[TV_P_ATTN_DOT] += tp - tq;
    // Per query: the max, then its non-zero weights as a list (position << 8 | weight) in position
    // order, written over its own scores (entry n <= the score u just read), without branches.
    for (int r = 0; r < rows; r++) {
        int32_t *si = sc + (size_t)r * T;
        int32_t m = INT32_MIN, total = 0, n = 0;
        for (int u = 0; u < T; u++) if (si[u] > m) m = si[u];
        for (int u = 0; u < T; u++) {
            const uint32_t gap = (uint32_t)(m - si[u]), ok = gap < (uint32_t)lim;
            const int32_t w = lut[ok ? gap : 0] & -(int32_t)ok;
            si[n] = u << 8 | w;
            total += w;
            n += w != 0;
        }
        nz[r] = n; sum[r] = total; cur[r] = 0;
        for (int d = 0; d < hd; d++) ac[r][d] = 0;
    }
    // weighted sums, a tile of value rows at a time; per query the tile's non-zero weights, 16 dims per pass
    for (int u0 = 0; u0 < T; u0 += ATT_PT) {
        const int un = T - u0 < ATT_PT ? T - u0 : ATT_PT;
        for (int u = 0; u < un; u++)
            for (int d = 0; d < hd; d++) tf[u][d] = vh[(size_t)(u0 + u) * hd + d];
        for (int r = 0; r < rows; r++) {
            if (nz[r] >= 1024) continue;
            const int32_t *li = sc + (size_t)r * T, end = (u0 + un) << 8;
            float wl[ATT_PT], w2[2 * ATT_PT + 8] __attribute__((aligned(8)));
            const float *vl[ATT_PT + 4];
            int n = 0, j = cur[r];
            for (; j < nz[r] && li[j] < end; j++, n++) { wl[n] = li[j] & 255; vl[n] = tf[(li[j] >> 8) - u0]; }
            cur[r] = j;
            if (!n) continue;
            if (ps) {               // even count (a zero weight pads), valid entries read past it
                const int ne = (n + 1) & ~1;
                for (int j = 0; j < n; j++) w2[2 * j] = w2[2 * j + 1] = wl[j];
                for (int j = n; j < ne + 2; j++) { w2[2 * j] = w2[2 * j + 1] = 0; vl[j] = vl[0]; }
                for (int d0 = 0; d0 < hd; d0 += 16) ps_wv16(w2, vl, ne, ac[r] + d0, d0 * 4);
                continue;
            }
            for (int d0 = 0; d0 < hd; d0 += 16) {
                float *o = ac[r] + d0;
                float b0 = o[0], b1 = o[1], b2 = o[2], b3 = o[3], b4 = o[4], b5 = o[5], b6 = o[6], b7 = o[7];
                float b8 = o[8], b9 = o[9], b10 = o[10], b11 = o[11], b12 = o[12], b13 = o[13], b14 = o[14], b15 = o[15];
                for (int j = 0; j < n; j++) {
                    const float *vg = vl[j] + d0, w = wl[j];
                    b0 += w * vg[0]; b1 += w * vg[1]; b2 += w * vg[2]; b3 += w * vg[3];
                    b4 += w * vg[4]; b5 += w * vg[5]; b6 += w * vg[6]; b7 += w * vg[7];
                    b8 += w * vg[8]; b9 += w * vg[9]; b10 += w * vg[10]; b11 += w * vg[11];
                    b12 += w * vg[12]; b13 += w * vg[13]; b14 += w * vg[14]; b15 += w * vg[15];
                }
                o[0] = b0; o[1] = b1; o[2] = b2; o[3] = b3; o[4] = b4; o[5] = b5; o[6] = b6; o[7] = b7;
                o[8] = b8; o[9] = b9; o[10] = b10; o[11] = b11; o[12] = b12; o[13] = b13; o[14] = b14; o[15] = b15;
            }
        }
    }
    for (int r = 0; r < rows; r++) {
        int32_t *ar = acc + (size_t)r * acc_stride;
        if (nz[r] < 1024) {
            for (int d = 0; d < hd; d++) ar[d] = (int32_t)ac[r][d];
            continue;
        }
        const int32_t *li = sc + (size_t)r * T;
        for (int d = 0; d < hd; d++) ar[d] = 0;
        for (int j = 0; j < nz[r]; j++) {
            const int32_t w = li[j] & 255;
            const int8_t *vu = vh + (size_t)(li[j] >> 8) * hd;
            for (int d = 0; d < hd; d++) ar[d] += w * vu[d];
        }
    }
    tv_prof[TV_P_ATTN_PV] += tv_prof_time() - tp;
}

static void *attn_create(int T, int heads, int head_dim) {
    kern_attn *a = tv_alloc(sizeof *a);
    a->T = T, a->heads = heads, a->hd = head_dim;
    size_t size = (size_t)heads * T * head_dim;
    a->kr = tv_alloc(size);
    a->vr = tv_alloc(size);
    a->sc = tv_alloc((size_t)ATT_TILE * T * sizeof(int32_t));
    a->isa = kern_isa_attn_create(T, heads, head_dim);
    return a;
}

static void attn_destroy(void *p) {
    kern_attn *a = p;
    if (a->isa) kern_isa_attn_free(a->isa);
    tv_free(a->kr); tv_free(a->vr); tv_free(a->sc); tv_free(a);
}

static void attn_put_kv(void *p, int t, const int8_t *k, const int8_t *v) {
    kern_attn *a = p;
    const int hd = a->hd;
    for (int h = 0; h < a->heads; h++) {
        memcpy(a->kr + ((size_t)h * a->T + t) * hd, k + h * hd, hd);
        memcpy(a->vr + ((size_t)h * a->T + t) * hd, v + h * hd, hd);
    }
    if (a->isa) kern_isa_attn_put(a->isa, t, k, v);
}

static void attn_run(void *p, const int8_t *q, int rows, const uint8_t *lut, int lim, float s_v, float *y) {
    const kern_attn *a = p;
    const int hd = a->hd, C = a->heads * hd;
    int32_t *acc = tv_alloc((size_t)(ATT_TILE + 1) * hd * sizeof(int32_t));
    int32_t sum[ATT_TILE + 1];
    for (int r0 = 0; r0 < rows; r0 += ATT_TILE) {
        const int n = rows - r0 < ATT_TILE ? rows - r0 : ATT_TILE;
        const int8_t *qt = q + (size_t)r0 * C;
        for (int h = 0; h < a->heads; h++) {
            float *yh = y + (size_t)r0 * C + h * hd;
            if (!(a->isa && kern_isa_attn_head(a, h, qt, C, n, lut, lim, acc, hd, sum)))
                attn_head_plain(a, h, qt, C, n, lut, lim, acc, hd, sum);
            uint64_t t0 = tv_prof_time();
            for (int r = 0; r < n; r++)
                for (int d = 0; d < hd; d++) yh[(size_t)r * C + d] = (float)acc[(size_t)r * hd + d] * (s_v / (float)sum[r]);
            tv_prof[TV_P_ATTN_PV] += tv_prof_time() - t0;
        }
    }
    tv_free(acc);
}

static const tv_attn_ops attn_ops = {attn_create, attn_destroy, attn_put_kv, attn_run};
#endif

void tv_parallel2(void (*fn)(void *), void *a, void *b) { fn(a); fn(b); }

void tv_dot_rows_i8(const int8_t *x, const int8_t *W, int N, int K, int32_t *out) {
    if (kern_isa_dot_rows_i8(x, W, N, K, out)) return;
#ifndef KERN_ISA_ALL
    int n = 0;
    for (; n + 4 <= N; n += 4) dot_1x4(x, W + (size_t)n * K, K, out + n);
    for (; n < N; n++) out[n] = dot1(x, W + (size_t)n * K, K);
#endif
}
