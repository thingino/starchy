// Ingenic T31 backend: single core, int32 accumulation, optional MXU2 (-mmxu2 -DTV_MXU2).
// Results equal tv_kernels_ref.c whenever the reference reports no QACC saturation:
// without saturation the per-chunk preload cancels and the sum is the same.
// MXU2 must not run on a T21/T23 (no MXU2: the first instruction panics the camera).
#include "tv_kernels.h"
#include <stdint.h>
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

// Per-linear data. Weights row-major [N4][K] (N padded to 4 with zero rows); the MXU2 kernels
// read them interleaved, 4 rows per 16-byte step: [N4/4][K/16][4][16], one sequential stream.
typedef struct {
    int8_t *w;
    float *scale;       // [N4] in_scale * ws[n]
    int run;            // 16-byte steps an int16 lane can accumulate without overflow, 0 = none
} t31_linear;

int tv_linear_prepare(tv_linear *L) {
    int N4 = (L->N + 3) & ~3, K = L->K;
    t31_linear *B = tv_alloc(sizeof *B);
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
#ifdef TV_MXU2
    // dadds_h adds x[2j] * w[2j] + x[2j+1] * w[2j+1] into int16 lane j. With |x| <= 128 a lane stays
    // exact over `run` steps when 128 * (sum of the |w| it sees) fits int16, for every row and lane.
    for (int run = K / 16; run > 1 && !B->run; run = run % 2 ? 1 : run / 2) {
        int ok = 1;
        for (int n = 0; n < L->N && ok; n++)
            for (int k0 = 0; k0 < K && ok; k0 += run * 16)
                for (int j = 0; j < 8 && ok; j++) {
                    int sum = 0;
                    for (int i = 0; i < run; i++) {
                        const int8_t *q = w + (size_t)n * K + k0 + i * 16 + 2 * j;
                        sum += abs(q[0]) + abs(q[1]);
                    }
                    ok = 128 * sum <= 32767;
                }
        if (ok) B->run = run;
    }
    int8_t *wi = tv_alloc((size_t)N4 * K);
    for (int n = 0; n < N4; n++)
        for (int k = 0; k < K; k++) wi[(size_t)(n / 4) * 4 * K + (k / 16) * 64 + (n % 4) * 16 + k % 16] = w[(size_t)n * K + k];
    tv_free(w);
    B->w = wi;
#endif
    if (getenv("TV_DEBUG_RUN")) fprintf(stderr, "linear N %d K %d run %d\n", L->N, L->K, B->run);
    L->backend = B;
    return 0;
}

void tv_linear_release(tv_linear *L) {
    t31_linear *B = L->backend;
    if (!B) return;
    tv_free(B->w); tv_free(B->scale); tv_free(B);
    L->backend = NULL;
}

#ifdef TV_MXU2
// Cost model on the XBurst1 (measured): MXU2 ops are pipelined but have 4-6 cycle latencies, a lane
// moved to a CPU register costs ~7 cycles, and a matrix that leaves L1 costs 3-6x. So: many
// independent accumulators, no lane extraction (sums are reduced with shuffles and the epilogue
// stays in vectors), and loops blocked so the weights and inputs in use fit L1.
typedef v16i8 v16i8_ua __attribute__((aligned(1), may_alias));
typedef v4i32 v4i32_ua __attribute__((aligned(1), may_alias));
typedef v4f32 v4f32_ua __attribute__((aligned(1), may_alias));
#define LDB(p) (*(const v16i8_ua *)(p))
#define LDF(p) (*(const v4f32_ua *)(p))
#define DOT __builtin_mxu2_dotps_h
#define DAH __builtin_mxu2_dadds_h
#define DAW __builtin_mxu2_dadds_w

// shufv(a, b, c)[i] = (c[i] & 1 ? a : b)[c[i] >> 1]: even / odd int32 lanes of a then b.
static const v16i8 SH_E = {1, 3, 5, 7, 17, 19, 21, 23, 0, 2, 4, 6, 16, 18, 20, 22};
static const v16i8 SH_O = {9, 11, 13, 15, 25, 27, 29, 31, 8, 10, 12, 14, 24, 26, 28, 30};
static const v8i16 ONE_H = {1, 1, 1, 1, 1, 1, 1, 1};

// {a0+a1, a2+a3, b0+b1, b2+b3}
static inline v4i32 pair_sums(v4i32 a, v4i32 b, v16i8 e, v16i8 o) {
    return __builtin_mxu2_add_w((v4i32)__builtin_mxu2_shufv((v16i8)a, (v16i8)b, e), (v4i32)__builtin_mxu2_shufv((v16i8)a, (v16i8)b, o));
}

// The four lane sums of four int32 vectors.
static inline v4i32 sum_rows(v4i32 b0, v4i32 b1, v4i32 b2, v4i32 b3, v16i8 e, v16i8 o) {
    return pair_sums(pair_sums(b0, b1, e, o), pair_sums(b2, b3, e, o), e, o);
}

#define MM_LOAD(k) \
    p0 = LDB(x0 + (k)); p1 = LDB(x1 + (k)); p2 = LDB(x2 + (k)); p3 = LDB(x3 + (k)); \
    r0 = LDB(w + 4 * (k)); r1 = LDB(w + 4 * (k) + 16); r2 = LDB(w + 4 * (k) + 32); r3 = LDB(w + 4 * (k) + 48)
#define MM_FIRST \
    v8i16 a00 = DOT(p0, r0), a01 = DOT(p0, r1), a02 = DOT(p0, r2), a03 = DOT(p0, r3); \
    v8i16 a10 = DOT(p1, r0), a11 = DOT(p1, r1), a12 = DOT(p1, r2), a13 = DOT(p1, r3); \
    v8i16 a20 = DOT(p2, r0), a21 = DOT(p2, r1), a22 = DOT(p2, r2), a23 = DOT(p2, r3); \
    v8i16 a30 = DOT(p3, r0), a31 = DOT(p3, r1), a32 = DOT(p3, r2), a33 = DOT(p3, r3)
#define MM_STEP(k) \
    MM_LOAD(k); \
    a00 = DAH(a00, p0, r0); a01 = DAH(a01, p0, r1); a02 = DAH(a02, p0, r2); a03 = DAH(a03, p0, r3); \
    a10 = DAH(a10, p1, r0); a11 = DAH(a11, p1, r1); a12 = DAH(a12, p1, r2); a13 = DAH(a13, p1, r3); \
    a20 = DAH(a20, p2, r0); a21 = DAH(a21, p2, r1); a22 = DAH(a22, p2, r2); a23 = DAH(a23, p2, r3); \
    a30 = DAH(a30, p3, r0); a31 = DAH(a31, p3, r1); a32 = DAH(a32, p3, r2); a33 = DAH(a33, p3, r3)
#define W32(a) __builtin_mxu2_dotps_w(a, one)
#define MM_REDUCE \
    *s0 = sum_rows(W32(a00), W32(a01), W32(a02), W32(a03), e, o); \
    *s1 = sum_rows(W32(a10), W32(a11), W32(a12), W32(a13), e, o); \
    *s2 = sum_rows(W32(a20), W32(a21), W32(a22), W32(a23), e, o); \
    *s3 = sum_rows(W32(a30), W32(a31), W32(a32), W32(a33), e, o)

// 4 input rows x 4 weight rows, int16 lanes; *sR = the 4 dots of row R. K = 128 in one run:
// straight-line, every load at a constant offset.
static inline __attribute__((always_inline)) void mm_4x4_k128(const int8_t *x0, const int8_t *w, v4i32 *s0, v4i32 *s1, v4i32 *s2, v4i32 *s3) {
    const v16i8 e = SH_E, o = SH_O;
    const v8i16 one = ONE_H;
    const int8_t *x1 = x0 + 128, *x2 = x0 + 256, *x3 = x0 + 384;
    v16i8 p0, p1, p2, p3, r0, r1, r2, r3;
    MM_LOAD(0);
    MM_FIRST;
    MM_STEP(16); MM_STEP(32); MM_STEP(48); MM_STEP(64); MM_STEP(80); MM_STEP(96); MM_STEP(112);
    MM_REDUCE;
}

// Any K, in runs of `run` 16-byte steps.
static inline __attribute__((always_inline)) void mm_4x4_run(const int8_t *x0, const int8_t *x1, const int8_t *x2, const int8_t *x3,
                                                               const int8_t *w, int K, int run, v4i32 *s0, v4i32 *s1, v4i32 *s2, v4i32 *s3) {
    const v16i8 e = SH_E, o = SH_O;
    const v8i16 one = ONE_H;
    v4i32 t0 = {0, 0, 0, 0}, t1 = t0, t2 = t0, t3 = t0;
    for (int k0 = 0; k0 < K; k0 += run * 16) {
        v16i8 p0, p1, p2, p3, r0, r1, r2, r3;
        MM_LOAD(k0);
        MM_FIRST;
        for (int k = k0 + 16; k < k0 + run * 16; k += 16) { MM_STEP(k); }
        MM_REDUCE;
        t0 = __builtin_mxu2_add_w(t0, *s0); t1 = __builtin_mxu2_add_w(t1, *s1);
        t2 = __builtin_mxu2_add_w(t2, *s2); t3 = __builtin_mxu2_add_w(t3, *s3);
    }
    *s0 = t0; *s1 = t1; *s2 = t2; *s3 = t3;
}

// Weights whose lanes could overflow int16: 2 rows at a time, int32 lanes (one byte pair is at
// most 2 * 128 * 127, so a single dotps_h always fits).
static inline __attribute__((always_inline)) void mm_2x4_w(const int8_t *x0, const int8_t *x1, const int8_t *w, int K, v4i32 *s0, v4i32 *s1) {
    const v16i8 e = SH_E, o = SH_O;
    const v8i16 one = ONE_H;
    v4i32 a0 = {0, 0, 0, 0}, a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    for (int k = 0; k < K; k += 16) {
        v16i8 p = LDB(x0 + k), q = LDB(x1 + k);
        v16i8 r0 = LDB(w + 4 * k), r1 = LDB(w + 4 * k + 16), r2 = LDB(w + 4 * k + 32), r3 = LDB(w + 4 * k + 48);
        v8i16 c0 = DOT(p, r0), c1 = DOT(p, r1), c2 = DOT(p, r2), c3 = DOT(p, r3);
        v8i16 d0 = DOT(q, r0), d1 = DOT(q, r1), d2 = DOT(q, r2), d3 = DOT(q, r3);
        a0 = DAW(a0, c0, one); a1 = DAW(a1, c1, one); a2 = DAW(a2, c2, one); a3 = DAW(a3, c3, one);
        b0 = DAW(b0, d0, one); b1 = DAW(b1, d1, one); b2 = DAW(b2, d2, one); b3 = DAW(b3, d3, one);
    }
    *s0 = sum_rows(a0, a1, a2, a3, e, o);
    *s1 = sum_rows(b0, b1, b2, b3, e, o);
}

enum { MM_K128, MM_RUN, MM_WIDE };  // kernel per layer: K = 128 in one int16 run, int16 runs, int32 lanes

static inline int mm_kind(const tv_linear *L) {
    const t31_linear *B = L->backend;
    return !B->run ? MM_WIDE : L->K == 128 && B->run == 8 ? MM_K128 : MM_RUN;
}

// y = sums * scale + bias for outputs n .. n+3 of one row, then the epilogue. cvt + fmadd is what
// the scalar expression compiles to on this CPU (madd.s is fused, and so is fmadd_w). Q8 leaves
// the address of the table entry (or the code) in oq; the caller fetches the bytes later.
static inline __attribute__((always_inline)) void epi_put(const int mode, v4i32 sums, v4f32 scale, v4f32 bias, v4f32 inv, v4i32 lut,
                                                            float *of, int32_t *oq) {
    v4f32 y = __builtin_mxu2_fmadd_w(bias, __builtin_mxu2_vcvtssw(sums), scale);
    if (mode == TV_EPI_STORE) *(v4f32_ua *)of = y;
    else if (mode == TV_EPI_ADD) *(v4f32_ua *)of = __builtin_mxu2_fadd_w(LDF(of), y);
    else {
        const v4f32 lo = {-127.0f, -127.0f, -127.0f, -127.0f}, hi = {127.0f, 127.0f, 127.0f, 127.0f};
        v4f32 q = __builtin_mxu2_fmin_w(__builtin_mxu2_fmax_w(__builtin_mxu2_fmul_w(y, inv), lo), hi);
        *(v4i32_ua *)oq = __builtin_mxu2_add_w(__builtin_mxu2_vcvtsws(q), lut);
    }
}

#define TV_MM_NB_MAX 64             // outputs per weight chunk

// A block at the edge: fewer rows than the kernel takes, or the last outputs of an N that is not
// a multiple of 4. Same arithmetic through memory.
static inline __attribute__((always_inline)) void mm_edge(const tv_linear *L, const int8_t *x0, int rows, int n, float *of, int32_t *oq,
                                               size_t of_stride, size_t oq_stride, const tv_epilogue *e) {
    const t31_linear *B = L->backend;
    const int K = L->K, N = L->N, valid = N - n < 4 ? N - n : 4;
    const int8_t *x1 = rows > 1 ? x0 + K : x0, *x2 = rows > 2 ? x0 + 2 * K : x0, *x3 = rows > 3 ? x0 + 3 * K : x0;
    const int8_t *w = B->w + (size_t)n * K;
    v4i32 s[4];
    if (B->run) mm_4x4_run(x0, x1, x2, x3, w, K, B->run, &s[0], &s[1], &s[2], &s[3]);
    else mm_2x4_w(x0, x1, w, K, &s[0], &s[1]);
    float scale_t[4] __attribute__((aligned(16))) = {0, 0, 0, 0}, bias_t[4] __attribute__((aligned(16))) = {0, 0, 0, 0}, y[4] __attribute__((aligned(16)));
    for (int j = 0; j < valid; j++) scale_t[j] = B->scale[n + j], bias_t[j] = L->bias[n + j];
    const v4f32 inv = __builtin_mxu2_mffpu_w(e->inv);
    const v4i32 lut = __builtin_mxu2_mfcpu_w(e->lut ? (int32_t)(intptr_t)(e->lut + 128) : 0);
    for (int r = 0; r < rows; r++) {
        if (e->mode == TV_EPI_Q8) {
            epi_put(TV_EPI_Q8, s[r], LDF(scale_t), LDF(bias_t), inv, lut, NULL, oq + r * oq_stride);
            continue;
        }
        float *o = of + r * of_stride;
        for (int j = 0; j < 4; j++) y[j] = j < valid ? o[j] : 0.0f;
        epi_put(e->mode, s[r], LDF(scale_t), LDF(bias_t), inv, lut, y, NULL);
        for (int j = 0; j < valid; j++) o[j] = y[j];
    }
}

// Blocks: about 16 KB of input rows and 8 KB of weights are live at a time; the weight chunk is
// walked once per group of rows, the rows stay in L1 for the whole chunk.
static inline __attribute__((always_inline)) void linear_run_t(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e,
                                                                 const int mode, const int kind) {
    const t31_linear *B = L->backend;
    const int K = kind == MM_K128 ? 128 : L->K, run = B->run;
    const int N = L->N, N4 = (N + 3) & ~3, RP = kind == MM_WIDE ? 2 : 4;
    int TB = (16384 / K) & ~3, NB = (8192 / K) & ~3;
    TB = TB < 4 ? 4 : TB;
    NB = NB < 4 ? 4 : NB > TV_MM_NB_MAX ? TV_MM_NB_MAX : NB;
    const v4f32 inv = __builtin_mxu2_mffpu_w(e->inv);
    const v4i32 lut = __builtin_mxu2_mfcpu_w(e->lut ? (int32_t)(intptr_t)(e->lut + 128) : 0);
    const float *scale = B->scale, *bias = L->bias;
    int32_t codes[4][TV_MM_NB_MAX] __attribute__((aligned(16)));
    for (int tb = 0; tb < T; tb += TB) {
        const int tb_end = tb + TB < T ? tb + TB : T;
        for (int nb = 0; nb < N4; nb += NB) {
            const int nb_end = nb + NB < N4 ? nb + NB : N4, nb_full = nb_end < (N & ~3) ? nb_end : (N & ~3);
            for (int t = tb; t < tb_end; t += RP) {
                const int rows = tb_end - t < RP ? tb_end - t : RP;
                const int8_t *x0 = x + (size_t)t * K;
                float *of = (float *)out + (size_t)t * N;
                int n = nb;
                if (rows == RP) {
                    for (; n < nb_full; n += 4) {
                        const int8_t *w = B->w + (size_t)n * K;
                        v4i32 s0, s1, s2, s3;
                        if (kind == MM_K128) mm_4x4_k128(x0, w, &s0, &s1, &s2, &s3);
                        else if (kind == MM_RUN) mm_4x4_run(x0, x0 + K, x0 + 2 * K, x0 + 3 * K, w, K, run, &s0, &s1, &s2, &s3);
                        else mm_2x4_w(x0, x0 + K, w, K, &s0, &s1);
                        const v4f32 sc = LDF(scale + n), bi = LDF(bias + n);
                        epi_put(mode, s0, sc, bi, inv, lut, of + n, codes[0] + (n - nb));
                        epi_put(mode, s1, sc, bi, inv, lut, of + N + n, codes[1] + (n - nb));
                        if (kind != MM_WIDE) {
                            epi_put(mode, s2, sc, bi, inv, lut, of + 2 * N + n, codes[2] + (n - nb));
                            epi_put(mode, s3, sc, bi, inv, lut, of + 3 * N + n, codes[3] + (n - nb));
                        }
                    }
                }
                for (; n < nb_end; n += 4) mm_edge(L, x0, rows, n, of + n, codes[0] + (n - nb), N, TV_MM_NB_MAX, e);
                if (mode == TV_EPI_Q8) {
                    const int count = (nb_end < N ? nb_end : N) - nb;
                    for (int r = 0; r < rows; r++) {
                        int8_t *o8 = (int8_t *)out + (size_t)(t + r) * N + nb;
                        const int32_t *c = codes[r];
                        if (e->lut) for (int j = 0; j < count; j++) o8[j] = *(const int8_t *)(intptr_t)c[j];
                        else for (int j = 0; j < count; j++) o8[j] = (int8_t)c[j];
                    }
                }
            }
        }
    }
}

#define TV_MM_INSTANCE(name, mode, kind) \
    static __attribute__((noinline)) void name(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e) { \
        linear_run_t(L, x, T, out, e, mode, kind); \
    }
TV_MM_INSTANCE(mm_store_k128, TV_EPI_STORE, MM_K128)
TV_MM_INSTANCE(mm_store_run, TV_EPI_STORE, MM_RUN)
TV_MM_INSTANCE(mm_store_wide, TV_EPI_STORE, MM_WIDE)
TV_MM_INSTANCE(mm_add_k128, TV_EPI_ADD, MM_K128)
TV_MM_INSTANCE(mm_add_run, TV_EPI_ADD, MM_RUN)
TV_MM_INSTANCE(mm_add_wide, TV_EPI_ADD, MM_WIDE)
TV_MM_INSTANCE(mm_q8_k128, TV_EPI_Q8, MM_K128)
TV_MM_INSTANCE(mm_q8_run, TV_EPI_Q8, MM_RUN)
TV_MM_INSTANCE(mm_q8_wide, TV_EPI_Q8, MM_WIDE)

static long linear_run_fast(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e) {
    static void (*const fn[3][3])(const tv_linear *, const int8_t *, int, void *, const tv_epilogue *) = {
        {mm_store_k128, mm_store_run, mm_store_wide}, {mm_add_k128, mm_add_run, mm_add_wide}, {mm_q8_k128, mm_q8_run, mm_q8_wide}};
    fn[e->mode][mm_kind(L)](L, x, T, out, e);
    return 0;
}

#ifdef TV_KERNEL_CHECK
// Debug build: every matmul is repeated with scalar code and compared bit for bit.
long tv_linear_run(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e) {
    const t31_linear *B = L->backend;
    const int K = L->K, N = L->N, es = e->mode == TV_EPI_Q8 ? 1 : 4;
    uint8_t *ref = malloc((size_t)T * N * es);
    memcpy(ref, out, (size_t)T * N * es);
    for (int t = 0; t < T; t++)
        for (int n = 0; n < N; n++) {
            int32_t acc = 0;
            for (int k = 0; k < K; k++) acc += x[(size_t)t * K + k] * B->w[(size_t)(n / 4) * 4 * K + (k / 16) * 64 + (n % 4) * 16 + k % 16];
            tv_epilogue_put(e, ref, (size_t)t * N + n, (float)acc * B->scale[n] + L->bias[n]);
        }
    linear_run_fast(L, x, T, out, e);
    static long reported;
    for (size_t i = 0; i < (size_t)T * N * es; i++)
        if (ref[i] != ((uint8_t *)out)[i]) {
            if (reported++ < 4) {
                fprintf(stderr, "KERNEL CHECK: N %d K %d run %d mode %d T %d: first difference at t %d n %d\n", N, K, B->run, e->mode, T,
                        (int)(i / es / N), (int)(i / es % N));
                size_t j0 = i / es;
                for (size_t j = j0; j < j0 + 8; j++)
                    if (es == 4) fprintf(stderr, "   n %d: ref %.9g got %.9g\n", (int)(j % N), ((float *)ref)[j], ((float *)out)[j]);
                    else fprintf(stderr, "   n %d: ref %d got %d\n", (int)(j % N), ((int8_t *)ref)[j], ((int8_t *)out)[j]);
                size_t nd = 0; for (size_t j = 0; j < (size_t)T * N; j++) nd += memcmp(ref + j * es, (uint8_t *)out + j * es, es) != 0;
                fprintf(stderr, "   %zu of %zu differ\n", nd, (size_t)T * N);
            }
            break;
        }
    free(ref);
    return 0;
}
#else
long tv_linear_run(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e) { return linear_run_fast(L, x, T, out, e); }
#endif

static void dot_1x4(const int8_t *x, const int8_t *w, int K, int32_t *y) {
    const v8i16 one = ONE_H;
    v4i32 s0 = {0, 0, 0, 0}, s1 = s0, s2 = s0, s3 = s0;
    const int8_t *w0 = w, *w1 = w + K, *w2 = w + 2 * K, *w3 = w + 3 * K;
    for (int k = 0; k < K; k += 16) {
        v16i8 a = LDB(x + k);
        s0 = DAW(s0, DOT(a, LDB(w0 + k)), one);
        s1 = DAW(s1, DOT(a, LDB(w1 + k)), one);
        s2 = DAW(s2, DOT(a, LDB(w2 + k)), one);
        s3 = DAW(s3, DOT(a, LDB(w3 + k)), one);
    }
    *(v4i32_ua *)y = sum_rows(s0, s1, s2, s3, SH_E, SH_O);
}

static int32_t dot1(const int8_t *x, const int8_t *w, int K) {
    const v8i16 one = ONE_H;
    v4i32 s = {0, 0, 0, 0};
    for (int k = 0; k < K; k += 16) s = DAW(s, DOT(LDB(x + k), LDB(w + k)), one);
    return s[0] + s[1] + s[2] + s[3];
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

static int32_t dot1(const int8_t *x, const int8_t *w, int K) {
    int32_t s = 0;
    for (int k = 0; k < K; k++) s += x[k] * w[k];
    return s;
}

long tv_linear_run(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e) {
    const t31_linear *B = L->backend;
    const int K = L->K, N = L->N;
    int32_t acc[4];
    for (int t = 0; t < T; t++)
        for (int n = 0; n < N; n += 4) {
            dot_1x4(x + (size_t)t * K, B->w + (size_t)n * K, K, acc);
            for (int j = 0; j < 4 && n + j < N; j++)
                tv_epilogue_put(e, out, (size_t)t * N + n + j, (float)acc[j] * B->scale[n + j] + L->bias[n + j]);
        }
    return 0;
}
#endif

void tv_parallel2(void (*fn)(void *), void *a, void *b) { fn(a); fn(b); }

void tv_dot_rows_i8(const int8_t *x, const int8_t *W, int N, int K, int32_t *out) {
    int n = 0;
    for (; n + 4 <= N; n += 4) dot_1x4(x, W + (size_t)n * K, K, out + n);
    for (; n < N; n++) out[n] = dot1(x, W + (size_t)n * K, K);
}
