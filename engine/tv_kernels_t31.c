// Ingenic T31 backend: single core, int32 accumulation, optional MXU2 (-mmxu2 -DTV_MXU2).
// Results equal tv_kernels_ref.c whenever the reference reports no QACC saturation:
// without saturation the per-chunk preload cancels and the sum is the same.
// MXU2 must not run on a T21/T23 (no MXU2: the first instruction panics the camera).
#include "tv_kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef TV_MXU2
#include <mxu2.h>
#endif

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

void tv_kernels_init(void) {}

// Weights row-major [Npad4][K]: the QACC layout interleaves 16 outputs per k.
int tv_linear_prepare(tv_linear *L) {
    int N4 = (L->N + 3) & ~3, K = L->K;
    int8_t *w = tv_alloc((size_t)N4 * K);
    memset(w, 0, (size_t)N4 * K);
    for (int n = 0; n < L->N; n++) {
        const int8_t *src = L->wq + (size_t)(n / 16) * K * 16 + n % 16;
        for (int k = 0; k < K; k++) w[(size_t)n * K + k] = src[k * 16];
    }
    L->backend = w;
    return 0;
}

void tv_linear_release(tv_linear *L) {
    tv_free(L->backend);
    L->backend = NULL;
}

#ifdef TV_MXU2
typedef v16i8 v16i8_ua __attribute__((aligned(1), may_alias));
static inline v16i8 ld8(const int8_t *p) { return *(const v16i8_ua *)p; }
static inline int32_t hsum(v4i32 v) { return v[0] + v[1] + v[2] + v[3]; }

// One byte pair sums to at most 2 * 128 * 127 = 32512, so each dotps_h result fits
// int16; it is widened into int32 lanes before the next one.
static void dot_1x4(const int8_t *x, const int8_t *w, int K, int32_t *y) {
    const v8i16 one = {1, 1, 1, 1, 1, 1, 1, 1};
    v4i32 s0 = {0, 0, 0, 0}, s1 = s0, s2 = s0, s3 = s0;
    const int8_t *w0 = w, *w1 = w + K, *w2 = w + 2 * K, *w3 = w + 3 * K;
    for (int k = 0; k < K; k += 16) {
        v16i8 a = ld8(x + k);
        s0 = __builtin_mxu2_dadds_w(s0, __builtin_mxu2_dotps_h(a, ld8(w0 + k)), one);
        s1 = __builtin_mxu2_dadds_w(s1, __builtin_mxu2_dotps_h(a, ld8(w1 + k)), one);
        s2 = __builtin_mxu2_dadds_w(s2, __builtin_mxu2_dotps_h(a, ld8(w2 + k)), one);
        s3 = __builtin_mxu2_dadds_w(s3, __builtin_mxu2_dotps_h(a, ld8(w3 + k)), one);
    }
    y[0] = hsum(s0); y[1] = hsum(s1); y[2] = hsum(s2); y[3] = hsum(s3);
}

static void dot_2x4(const int8_t *x0, const int8_t *x1, const int8_t *w, int K, int32_t *y0, int32_t *y1) {
    const v8i16 one = {1, 1, 1, 1, 1, 1, 1, 1};
    v4i32 a0 = {0, 0, 0, 0}, a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    const int8_t *w0 = w, *w1 = w + K, *w2 = w + 2 * K, *w3 = w + 3 * K;
    for (int k = 0; k < K; k += 16) {
        v16i8 p = ld8(x0 + k), q = ld8(x1 + k);
        v16i8 r0 = ld8(w0 + k), r1 = ld8(w1 + k), r2 = ld8(w2 + k), r3 = ld8(w3 + k);
        a0 = __builtin_mxu2_dadds_w(a0, __builtin_mxu2_dotps_h(p, r0), one);
        b0 = __builtin_mxu2_dadds_w(b0, __builtin_mxu2_dotps_h(q, r0), one);
        a1 = __builtin_mxu2_dadds_w(a1, __builtin_mxu2_dotps_h(p, r1), one);
        b1 = __builtin_mxu2_dadds_w(b1, __builtin_mxu2_dotps_h(q, r1), one);
        a2 = __builtin_mxu2_dadds_w(a2, __builtin_mxu2_dotps_h(p, r2), one);
        b2 = __builtin_mxu2_dadds_w(b2, __builtin_mxu2_dotps_h(q, r2), one);
        a3 = __builtin_mxu2_dadds_w(a3, __builtin_mxu2_dotps_h(p, r3), one);
        b3 = __builtin_mxu2_dadds_w(b3, __builtin_mxu2_dotps_h(q, r3), one);
    }
    y0[0] = hsum(a0); y0[1] = hsum(a1); y0[2] = hsum(a2); y0[3] = hsum(a3);
    y1[0] = hsum(b0); y1[1] = hsum(b1); y1[2] = hsum(b2); y1[3] = hsum(b3);
}

static int32_t dot1(const int8_t *x, const int8_t *w, int K) {
    const v8i16 one = {1, 1, 1, 1, 1, 1, 1, 1};
    v4i32 s = {0, 0, 0, 0};
    for (int k = 0; k < K; k += 16) s = __builtin_mxu2_dadds_w(s, __builtin_mxu2_dotps_h(ld8(x + k), ld8(w + k)), one);
    return hsum(s);
}
#else
static void dot_1x4(const int8_t *x, const int8_t *w, int K, int32_t *y) {
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const int8_t *w0 = w, *w1 = w + K, *w2 = w + 2 * K, *w3 = w + 3 * K;
    for (int k = 0; k < K; k++) {
        int32_t a = x[k];
        s0 += a * w0[k]; s1 += a * w1[k]; s2 += a * w2[k]; s3 += a * w3[k];
    }
    y[0] = s0; y[1] = s1; y[2] = s2; y[3] = s3;
}

static void dot_2x4(const int8_t *x0, const int8_t *x1, const int8_t *w, int K, int32_t *y0, int32_t *y1) {
    dot_1x4(x0, w, K, y0);
    dot_1x4(x1, w, K, y1);
}

static int32_t dot1(const int8_t *x, const int8_t *w, int K) {
    int32_t s = 0;
    for (int k = 0; k < K; k++) s += x[k] * w[k];
    return s;
}
#endif

long tv_linear_run(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e) {
    const int K = L->K, N = L->N;
    const int8_t *W = L->backend;
    int32_t acc[2][4];
    for (int t = 0; t < T; t += 2) {
        const int8_t *x0 = x + (size_t)t * K;
        const int two = t + 1 < T;
        for (int n = 0; n < N; n += 4) {
            if (two) dot_2x4(x0, x0 + K, W + (size_t)n * K, K, acc[0], acc[1]);
            else dot_1x4(x0, W + (size_t)n * K, K, acc[0]);
            for (int r = 0; r <= two; r++)
                for (int j = 0; j < 4 && n + j < N; j++)
                    tv_epilogue_put(e, out, (size_t)(t + r) * N + n + j,
                                    (float)acc[r][j] * (L->in_scale * L->ws[n + j]) + L->bias[n + j]);
        }
    }
    return 0;
}

void tv_parallel2(void (*fn)(void *), void *a, void *b) { fn(a); fn(b); }

void tv_dot_rows_i8(const int8_t *x, const int8_t *W, int N, int K, int32_t *out) {
    int n = 0;
    for (; n + 4 <= N; n += 4) dot_1x4(x, W + (size_t)n * K, K, out + n);
    for (; n < N; n++) out[n] = dot1(x, W + (size_t)n * K, K);
}
