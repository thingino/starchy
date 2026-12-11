#ifdef TV_MXU3
#define _GNU_SOURCE                 // sched_setaffinity
#endif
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

static const tv_attn_ops attn_ops;
#ifndef TV_MXU2
static void ps_init(void);
#endif
#if defined(__mips__) && defined(__mips_hard_float) && !defined(TV_MXU2)
static int g_ps;                    // paired single usable (ps_init)
#else
#define g_ps 0
#endif
static float i8f[256];              // int8 -> float, indexed by the byte (ps_init)
#ifdef TV_MXU2
unsigned tv_cvt_bad;

// Each lane of the three conversions against the FPU (see tv_cvt_bad).
static TV_KERNEL_FN unsigned cvt_test(void) {
    static const float f[4] __attribute__((aligned(16))) = {1.5f, -2.5f, 3.5f, -100.25f};
    static const int32_t w[4] __attribute__((aligned(16))) = {7, -9, 1 << 20, -123456};
    tv_v4u x = {.f = *(const v4f32 *)f}, y = {.i = *(const v4i32 *)w}, r, t, c;
    r.i = __builtin_mxu2_vcvtsws(x.f);
    t.i = __builtin_mxu2_vtruncsws(x.f);
    c.f = __builtin_mxu2_vcvtssw(y.i);
    unsigned bad = 0;
    for (int l = 0; l < 4; l++)
        if (r.w[l] != tv_fpu_cvt_ws(f[l]) || t.w[l] != tv_fpu_trunc_ws(f[l]) || c.s[l] != tv_fpu_cvt_sw(w[l])) bad |= 1u << l;
    return bad;
}
#endif

#ifdef TV_MXU3
#include <mxu3.h>
#include <sched.h>
#endif

void tv_kernels_init(void) {
    tv_attn_fast = &attn_ops;
#ifdef TV_MXU3
    // A T40's second core has no MXU3: its first MXU3 instruction traps, and on some kernels hangs
    // the board, while /proc/cpuinfo still lists the unit on both cores. On a T40 keep this
    // process, and the threads it creates later, on CPU 0 (the T41 and A1 have it on both).
    // Then clear the MXU3 control register, which a new process inherits with stale bits.
    char dt[256] = {0};
    FILE *f = fopen("/proc/device-tree/compatible", "rb");
    size_t n = f ? fread(dt, 1, sizeof dt - 1, f) : 0;
    if (f) fclose(f);
    for (size_t i = 0; i < n; i++) if (!dt[i]) dt[i] = ' ';
    if (strstr(dt, "ingenic,t40") || strstr(dt, "ingenic,shark")) {
        cpu_set_t cpus;
        CPU_ZERO(&cpus);
        CPU_SET(0, &cpus);
        sched_setaffinity(0, sizeof cpus, &cpus);
    }
    _mx512_ctcmxu(31, 0);
#endif
#ifdef TV_MXU2
    tv_cvt_bad = cvt_test();
#endif
#ifndef TV_MXU2
    ps_init();
#endif
}
int tv_paired_single(void) { return g_ps; }

// Per-linear data. Weights row-major [N4][K] (N padded to 4 with zero rows); the MXU2 kernels
// read them interleaved, 4 rows per 16-byte step: [N4/4][K/16][4][16], one sequential stream.
typedef struct {
    int8_t *w;
    float *scale;       // [N4] in_scale * ws[n]
    int run;            // 16-byte steps an int16 lane can accumulate without overflow, 0 = none
    int nib;            // plain C: all weights in [-7, 7], stored + 8 (see mm_mix)
    int32_t *wsum;      // plain C, nib: sum of each output's weights [N4]
    int mxu3;           // XBurst2 MXU3: w is [N16/16][K/4][16][4] (16 outputs x 4 k per 64-byte vector)
} t31_linear;

int tv_linear_prepare(tv_linear *L) {
    int N4 = (L->N + 3) & ~3, K = L->K;
    t31_linear *B = tv_alloc(sizeof *B);
    B->mxu3 = 0;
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
#else
#ifdef TV_MXU3
    if (K % 64 == 0) {
        const int N16 = (L->N + 15) & ~15;
        int8_t *w3 = tv_alloc((size_t)N16 * K);
        memset(w3, 0, (size_t)N16 * K);
        for (int n = 0; n < L->N; n++)
            for (int k = 0; k < K; k++) w3[((size_t)(n / 16) * (K / 4) + k / 4) * 64 + (n % 16) * 4 + k % 4] = w[(size_t)n * K + k];
        tv_free(w);
        B->w = w3;
        B->mxu3 = 1;
        L->backend = B;
        return 0;
    }
#endif
    if (K > 1024) return -1;        // the float sums below are exact only up to K = 1024
    if (g_ps && K % 8 == 0) {       // paired single: row-major [N4][K], converted to float a block at a time
        B->w = w;
        L->backend = B;
        return 0;
    }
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
#endif
    L->backend = B;
    return 0;
}

void tv_linear_release(tv_linear *L) {
    t31_linear *B = L->backend;
    if (!B) return;
    tv_free(B->w); tv_free(B->scale);
#ifndef TV_MXU2
    tv_free(B->wsum);
#endif
    tv_free(B);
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

// One 16-byte step of the 4x4 kernel. Back-to-back vector loads stall each other on this core,
// so the next step's 8 vectors are loaded one at a time between the products, each right after
// the last use of its register: no extra registers, and no product waits on a load.
#define MM_LOAD(k) \
    p0 = LDB(x0 + (k)); p1 = LDB(x1 + (k)); p2 = LDB(x2 + (k)); p3 = LDB(x3 + (k)); \
    r0 = LDB(w + 4 * (k)); r1 = LDB(w + 4 * (k) + 16); r2 = LDB(w + 4 * (k) + 32); r3 = LDB(w + 4 * (k) + 48)
#define MM_ROWS(OP, k) \
    OP(a00, p0, r0); OP(a01, p0, r1); OP(a02, p0, r2); OP(a03, p0, r3); p0 = LDB(x0 + (k)); \
    OP(a10, p1, r0); OP(a11, p1, r1); OP(a12, p1, r2); OP(a13, p1, r3); p1 = LDB(x1 + (k)); \
    OP(a20, p2, r0); OP(a21, p2, r1); OP(a22, p2, r2); OP(a23, p2, r3); p2 = LDB(x2 + (k)); \
    OP(a30, p3, r0); r0 = LDB(w + 4 * (k)); OP(a31, p3, r1); r1 = LDB(w + 4 * (k) + 16); \
    OP(a32, p3, r2); r2 = LDB(w + 4 * (k) + 32); OP(a33, p3, r3); r3 = LDB(w + 4 * (k) + 48); p3 = LDB(x3 + (k))
#define MM_ROWS_LAST(OP) \
    OP(a00, p0, r0); OP(a01, p0, r1); OP(a02, p0, r2); OP(a03, p0, r3); OP(a10, p1, r0); OP(a11, p1, r1); OP(a12, p1, r2); OP(a13, p1, r3); \
    OP(a20, p2, r0); OP(a21, p2, r1); OP(a22, p2, r2); OP(a23, p2, r3); OP(a30, p3, r0); OP(a31, p3, r1); OP(a32, p3, r2); OP(a33, p3, r3)
#define MM_SET(a, p, r) a = DOT(p, r)
#define MM_ACC(a, p, r) a = DAH(a, p, r)
#define MM_ACCS v8i16 a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33
// The 16 lane sums, level by level over all 4 rows (an instruction right behind its producer
// would wait out the 4-8 cycle latency): widen, pair sums within a vector, then across vectors.
#define W32(a) __builtin_mxu2_dotps_w(a, one)
#define SHE(a, b) (v4i32)__builtin_mxu2_shufv((v16i8)(a), (v16i8)(b), e)
#define SHO(a, b) (v4i32)__builtin_mxu2_shufv((v16i8)(a), (v16i8)(b), o)
#define MM_REDUCE \
    v4i32 b00 = W32(a00), b01 = W32(a01), b02 = W32(a02), b03 = W32(a03), b10 = W32(a10), b11 = W32(a11), b12 = W32(a12), b13 = W32(a13); \
    v4i32 b20 = W32(a20), b21 = W32(a21), b22 = W32(a22), b23 = W32(a23), b30 = W32(a30), b31 = W32(a31), b32 = W32(a32), b33 = W32(a33); \
    v4i32 e0 = SHE(b00, b01), o0 = SHO(b00, b01), e1 = SHE(b02, b03), o1 = SHO(b02, b03); \
    v4i32 e2 = SHE(b10, b11), o2 = SHO(b10, b11), e3 = SHE(b12, b13), o3 = SHO(b12, b13); \
    b00 = __builtin_mxu2_add_w(e0, o0); b02 = __builtin_mxu2_add_w(e1, o1); b10 = __builtin_mxu2_add_w(e2, o2); b12 = __builtin_mxu2_add_w(e3, o3); \
    e0 = SHE(b20, b21); o0 = SHO(b20, b21); e1 = SHE(b22, b23); o1 = SHO(b22, b23); \
    e2 = SHE(b30, b31); o2 = SHO(b30, b31); e3 = SHE(b32, b33); o3 = SHO(b32, b33); \
    b20 = __builtin_mxu2_add_w(e0, o0); b22 = __builtin_mxu2_add_w(e1, o1); b30 = __builtin_mxu2_add_w(e2, o2); b32 = __builtin_mxu2_add_w(e3, o3); \
    e0 = SHE(b00, b02); o0 = SHO(b00, b02); e1 = SHE(b10, b12); o1 = SHO(b10, b12); \
    e2 = SHE(b20, b22); o2 = SHO(b20, b22); e3 = SHE(b30, b32); o3 = SHO(b30, b32); \
    *s0 = __builtin_mxu2_add_w(e0, o0); *s1 = __builtin_mxu2_add_w(e1, o1); *s2 = __builtin_mxu2_add_w(e2, o2); *s3 = __builtin_mxu2_add_w(e3, o3)

// 4 input rows x 4 weight rows, int16 lanes; *sR = the 4 dots of row R. K = 128 in one run:
// straight-line, every load at a constant offset.
static inline __attribute__((always_inline)) void mm_4x4_k128(const int8_t *x0, const int8_t *w, v4i32 *s0, v4i32 *s1, v4i32 *s2, v4i32 *s3) {
    const v16i8 e = SH_E, o = SH_O;
    const v8i16 one = ONE_H;
    const int8_t *x1 = x0 + 128, *x2 = x0 + 256, *x3 = x0 + 384;
    v16i8 p0, p1, p2, p3, r0, r1, r2, r3;
    MM_ACCS;
    MM_LOAD(0);
    MM_ROWS(MM_SET, 16); MM_ROWS(MM_ACC, 32); MM_ROWS(MM_ACC, 48); MM_ROWS(MM_ACC, 64);
    MM_ROWS(MM_ACC, 80); MM_ROWS(MM_ACC, 96); MM_ROWS(MM_ACC, 112); MM_ROWS_LAST(MM_ACC);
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
        MM_ACCS;
        MM_LOAD(k0);
        MM_ROWS(MM_SET, k0 + 16);
        for (int k = k0 + 32; k < k0 + run * 16; k += 16) { MM_ROWS(MM_ACC, k); }
        MM_ROWS_LAST(MM_ACC);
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
    v4f32 y = __builtin_mxu2_fmadd_w(bias, tv_vcvtssw(sums), scale);
    if (mode == TV_EPI_STORE) *(v4f32_ua *)of = y;
    else if (mode == TV_EPI_ADD) *(v4f32_ua *)of = __builtin_mxu2_fadd_w(LDF(of), y);
    else {
        const v4f32 lo = {-127.0f, -127.0f, -127.0f, -127.0f}, hi = {127.0f, 127.0f, 127.0f, 127.0f};
        v4f32 q = __builtin_mxu2_fmin_w(__builtin_mxu2_fmax_w(__builtin_mxu2_fmul_w(y, inv), lo), hi);
        *(v4i32_ua *)oq = __builtin_mxu2_add_w(tv_vcvtsws(q), lut);
    }
}

#define TV_MM_NB_MAX 64             // outputs per weight chunk

// The epilogue of `nrows` (2 or 4) rows of one block, level by level: all converts, all
// multiply-adds, ... so that no instruction waits on the one before it. Same operations per
// output as epi_put.
static inline __attribute__((always_inline)) void epi_rows(const int mode, const int nrows, v4i32 s0, v4i32 s1, v4i32 s2, v4i32 s3, v4f32 scale,
                                                             v4f32 bias, v4f32 inv, v4i32 lut, float *of, size_t stride, int32_t *oq) {
    v4f32 f0 = tv_vcvtssw(s0), f1 = tv_vcvtssw(s1), f2 = f0, f3 = f0;
    if (nrows == 4) f2 = tv_vcvtssw(s2), f3 = tv_vcvtssw(s3);
    f0 = __builtin_mxu2_fmadd_w(bias, f0, scale); f1 = __builtin_mxu2_fmadd_w(bias, f1, scale);
    if (nrows == 4) f2 = __builtin_mxu2_fmadd_w(bias, f2, scale), f3 = __builtin_mxu2_fmadd_w(bias, f3, scale);
    if (mode == TV_EPI_Q8) {
        const v4f32 lo = {-127.0f, -127.0f, -127.0f, -127.0f}, hi = {127.0f, 127.0f, 127.0f, 127.0f};
        f0 = __builtin_mxu2_fmul_w(f0, inv); f1 = __builtin_mxu2_fmul_w(f1, inv);
        if (nrows == 4) f2 = __builtin_mxu2_fmul_w(f2, inv), f3 = __builtin_mxu2_fmul_w(f3, inv);
        f0 = __builtin_mxu2_fmax_w(f0, lo); f1 = __builtin_mxu2_fmax_w(f1, lo);
        if (nrows == 4) f2 = __builtin_mxu2_fmax_w(f2, lo), f3 = __builtin_mxu2_fmax_w(f3, lo);
        f0 = __builtin_mxu2_fmin_w(f0, hi); f1 = __builtin_mxu2_fmin_w(f1, hi);
        if (nrows == 4) f2 = __builtin_mxu2_fmin_w(f2, hi), f3 = __builtin_mxu2_fmin_w(f3, hi);
        s0 = tv_vcvtsws(f0); s1 = tv_vcvtsws(f1);
        if (nrows == 4) s2 = tv_vcvtsws(f2), s3 = tv_vcvtsws(f3);
        s0 = __builtin_mxu2_add_w(s0, lut); s1 = __builtin_mxu2_add_w(s1, lut);
        if (nrows == 4) s2 = __builtin_mxu2_add_w(s2, lut), s3 = __builtin_mxu2_add_w(s3, lut);
        *(v4i32_ua *)oq = s0; *(v4i32_ua *)(oq + TV_MM_NB_MAX) = s1;
        if (nrows == 4) *(v4i32_ua *)(oq + 2 * TV_MM_NB_MAX) = s2, *(v4i32_ua *)(oq + 3 * TV_MM_NB_MAX) = s3;
        return;
    }
    if (mode == TV_EPI_ADD) {
        v4f32 o0 = LDF(of), o1 = LDF(of + stride), o2 = o0, o3 = o0;
        if (nrows == 4) o2 = LDF(of + 2 * stride), o3 = LDF(of + 3 * stride);
        f0 = __builtin_mxu2_fadd_w(o0, f0); f1 = __builtin_mxu2_fadd_w(o1, f1);
        if (nrows == 4) f2 = __builtin_mxu2_fadd_w(o2, f2), f3 = __builtin_mxu2_fadd_w(o3, f3);
    }
    *(v4f32_ua *)of = f0; *(v4f32_ua *)(of + stride) = f1;
    if (nrows == 4) *(v4f32_ua *)(of + 2 * stride) = f2, *(v4f32_ua *)(of + 3 * stride) = f3;
}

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
                        const int8_t *w = B->w + (size_t)n * K, *xr = x0;
                        // The rows are the same for every n. Seen as loop invariants (Q8 stores only
                        // to a local buffer) GCC hoists all 32 row vectors and spills the accumulators.
                        __asm__ volatile("" : "+r"(xr));
                        v4i32 s0, s1, s2 = {0, 0, 0, 0}, s3 = s2;
                        if (kind == MM_K128) mm_4x4_k128(xr, w, &s0, &s1, &s2, &s3);
                        else if (kind == MM_RUN) mm_4x4_run(xr, xr + K, xr + 2 * K, xr + 3 * K, w, K, run, &s0, &s1, &s2, &s3);
                        else mm_2x4_w(xr, xr + K, w, K, &s0, &s1);
                        epi_rows(mode, RP, s0, s1, s2, s3, LDF(scale + n), LDF(bias + n), inv, lut, of + n, N, codes[0] + (n - nb));
                    }
                }
                for (; n < nb_end; n += 4) mm_edge(L, x0, rows, n, of + n, codes[0] + (n - nb), N, TV_MM_NB_MAX, e);
                if (mode == TV_EPI_Q8) {
                    const int count = (nb_end < N ? nb_end : N) - nb;
                    for (int r = 0; r < rows; r++) {
                        int8_t *o8 = (int8_t *)out + (size_t)(t + r) * N + nb;
                        const int32_t *c = codes[r];
                        int j = 0;
                        if (e->lut)
                            for (; j + 4 <= count; j += 4) {    // addresses first, then the bytes: no load waits on a load
                                const int8_t *p0 = (const int8_t *)(intptr_t)c[j], *p1 = (const int8_t *)(intptr_t)c[j + 1];
                                const int8_t *p2 = (const int8_t *)(intptr_t)c[j + 2], *p3 = (const int8_t *)(intptr_t)c[j + 3];
                                int8_t v0 = *p0, v1 = *p1, v2 = *p2, v3 = *p3;
                                o8[j] = v0; o8[j + 1] = v1; o8[j + 2] = v2; o8[j + 3] = v3;
                            }
                        for (; j < count; j++) o8[j] = e->lut ? *(const int8_t *)(intptr_t)c[j] : (int8_t)c[j];
                    }
                }
            }
        }
    }
}

#define TV_MM_INSTANCE(name, mode, kind) \
    static TV_KERNEL_FN void name(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e) { \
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

// Paired single (T21/T23: their only SIMD). The FPU runs madd.ps, two float multiply-adds, at the
// rate of one madd.s. With 32-bit FPU registers (FIR.F64 = 0) a pair is an even/odd register pair,
// even = lane 0, so ldc1 of two consecutive floats fills both lanes. GCC emits .ps only with
// -mfp64, hence the hand-written loops; madd.ps is written as a .word. The lanes hold separate
// partial sums of exact integer products, added at the end, so the results stay exact integers.
#if defined(__mips__) && defined(__mips_hard_float) && !defined(TV_MXU2)
#define PS_STR_(x) #x
#define PS_STR(x) PS_STR_(x)
#define PS_MADD(fd, fs, ft) ".word 0x4C000026 | (" PS_STR(fd) "<<21) | (" PS_STR(ft) "<<16) | (" PS_STR(fs) "<<11) | (" PS_STR(fd) "<<6)\n"
#define PS_CLOBBER "$f0","$f1","$f2","$f3","$f4","$f5","$f6","$f7","$f8","$f9","$f10","$f11","$f12","$f13","$f14","$f15", \
                   "$f16","$f17","$f18","$f19","$f20","$f21","$f22","$f23","$f24","$f25","$f26","$f27", \
                   "$f28","$f29","$f30","$f31"
#include <setjmp.h>
#include <signal.h>
static sigjmp_buf ps_trap;
static void ps_sigill(int sig) { (void)sig; siglongjmp(ps_trap, 1); }

// Dot products of rows x0..x3 with rows y0, y1 over 2 * np floats (np a multiple of 4, all
// 8-byte aligned; reads 8 bytes past each row). Row r and column c: o[4r + 2c] + o[4r + 2c + 1].
// madd.ps takes 2 cycles and an ldc1 issued right after one is nearly free, while grouped loads
// cost 2 cycles each (T21N): so every load fetches the next step's pair right after a madd.ps,
// y alternating between f24/f26 and f28/f30, and the pointer steps fill the remaining slots.
static void ps_dot_4x2(const float *x0, const float *x1, const float *x2, const float *x3, const float *y0,
                       const float *y1, int np, float *o) {
    __asm__ volatile(
        ".set push\n .set noreorder\n"
        "mtc1 $zero,$f0\n mtc1 $zero,$f1\n mtc1 $zero,$f2\n mtc1 $zero,$f3\n mtc1 $zero,$f4\n mtc1 $zero,$f5\n"
        "mtc1 $zero,$f6\n mtc1 $zero,$f7\n mtc1 $zero,$f8\n mtc1 $zero,$f9\n mtc1 $zero,$f10\n mtc1 $zero,$f11\n"
        "mtc1 $zero,$f12\n mtc1 $zero,$f13\n mtc1 $zero,$f14\n mtc1 $zero,$f15\n"
        "ldc1 $f24,0(%[y0])\n ldc1 $f26,0(%[y1])\n ldc1 $f16,0(%[x0])\n ldc1 $f18,0(%[x1])\n"
        "ldc1 $f20,0(%[x2])\n ldc1 $f22,0(%[x3])\n"
        "1:\n"
        PS_MADD(0, 16, 24)
        "ldc1 $f28,8(%[y0])\n"
        PS_MADD(4, 18, 24)
        "ldc1 $f30,8(%[y1])\n"
        PS_MADD(8, 20, 24)
        "addiu %[np],%[np],-4\n"
        PS_MADD(12, 22, 24)
        PS_MADD(2, 16, 26)
        "ldc1 $f16,8(%[x0])\n"
        PS_MADD(6, 18, 26)
        "ldc1 $f18,8(%[x1])\n"
        PS_MADD(10, 20, 26)
        "ldc1 $f20,8(%[x2])\n"
        PS_MADD(14, 22, 26)
        "ldc1 $f22,8(%[x3])\n"
        PS_MADD(0, 16, 28)
        "ldc1 $f24,16(%[y0])\n"
        PS_MADD(4, 18, 28)
        "ldc1 $f26,16(%[y1])\n"
        PS_MADD(8, 20, 28)
        "addiu %[y0],%[y0],32\n"
        PS_MADD(12, 22, 28)
        "addiu %[y1],%[y1],32\n"
        PS_MADD(2, 16, 30)
        "ldc1 $f16,16(%[x0])\n"
        PS_MADD(6, 18, 30)
        "ldc1 $f18,16(%[x1])\n"
        PS_MADD(10, 20, 30)
        "ldc1 $f20,16(%[x2])\n"
        PS_MADD(14, 22, 30)
        "ldc1 $f22,16(%[x3])\n"
        PS_MADD(0, 16, 24)
        "ldc1 $f28,-8(%[y0])\n"
        PS_MADD(4, 18, 24)
        "ldc1 $f30,-8(%[y1])\n"
        PS_MADD(8, 20, 24)
        "addiu %[x0],%[x0],32\n"
        PS_MADD(12, 22, 24)
        "addiu %[x1],%[x1],32\n"
        PS_MADD(2, 16, 26)
        "ldc1 $f16,-8(%[x0])\n"
        PS_MADD(6, 18, 26)
        "ldc1 $f18,-8(%[x1])\n"
        PS_MADD(10, 20, 26)
        "ldc1 $f20,24(%[x2])\n"
        PS_MADD(14, 22, 26)
        "ldc1 $f22,24(%[x3])\n"
        PS_MADD(0, 16, 28)
        "ldc1 $f24,0(%[y0])\n"
        PS_MADD(4, 18, 28)
        "ldc1 $f26,0(%[y1])\n"
        PS_MADD(8, 20, 28)
        "addiu %[x2],%[x2],32\n"
        PS_MADD(12, 22, 28)
        "addiu %[x3],%[x3],32\n"
        PS_MADD(2, 16, 30)
        "ldc1 $f16,0(%[x0])\n"
        PS_MADD(6, 18, 30)
        "ldc1 $f18,0(%[x1])\n"
        PS_MADD(10, 20, 30)
        "ldc1 $f20,0(%[x2])\n"
        PS_MADD(14, 22, 30)
        "bnez %[np],1b\n ldc1 $f22,0(%[x3])\n"
        "sdc1 $f0,0(%[o])\n sdc1 $f2,8(%[o])\n sdc1 $f4,16(%[o])\n sdc1 $f6,24(%[o])\n"
        "sdc1 $f8,32(%[o])\n sdc1 $f10,40(%[o])\n sdc1 $f12,48(%[o])\n sdc1 $f14,56(%[o])\n"
        ".set pop\n"
        : [x0] "+r"(x0), [x1] "+r"(x1), [x2] "+r"(x2), [x3] "+r"(x3), [y0] "+r"(y0), [y1] "+r"(y1), [np] "+r"(np)
        : [o] "r"(o)
        : "memory", PS_CLOBBER);
}

// acc[0..15] += w[j] * v[j][off / 4 + 0..15] for j < n (n even, > 0); w2 holds each weight twice (w, w),
// acc and the value rows 8-byte aligned. Reads w2 and v two entries past n (valid rows), and
// two values per pass with the loads in the slots after each madd.ps, as in ps_dot_4x2.
static void ps_wv16(const float *w2, const float *const *v, int n, float *acc, int off) {
    const float *tc, *tn;
    __asm__ volatile(
        ".set push\n .set noreorder\n"
        "ldc1 $f0,0(%[a])\n ldc1 $f2,8(%[a])\n ldc1 $f4,16(%[a])\n ldc1 $f6,24(%[a])\n"
        "ldc1 $f8,32(%[a])\n ldc1 $f10,40(%[a])\n ldc1 $f12,48(%[a])\n ldc1 $f14,56(%[a])\n"
        "lw %[tc],0(%[v])\n lw %[tn],4(%[v])\n ldc1 $f16,0(%[w])\n ldc1 $f26,8(%[w])\n"
        "addu %[tc],%[tc],%[off]\n addu %[tn],%[tn],%[off]\n"
        "ldc1 $f18,0(%[tc])\n ldc1 $f20,8(%[tc])\n ldc1 $f22,16(%[tc])\n ldc1 $f24,24(%[tc])\n"
        "1:\n"
        PS_MADD(0, 16, 18)
        "ldc1 $f18,32(%[tc])\n"
        PS_MADD(2, 16, 20)
        "ldc1 $f20,40(%[tc])\n"
        PS_MADD(4, 16, 22)
        "ldc1 $f22,48(%[tc])\n"
        PS_MADD(6, 16, 24)
        "ldc1 $f24,56(%[tc])\n"
        PS_MADD(8, 16, 18)
        "ldc1 $f18,0(%[tn])\n"
        PS_MADD(10, 16, 20)
        "ldc1 $f20,8(%[tn])\n"
        PS_MADD(12, 16, 22)
        "ldc1 $f22,16(%[tn])\n"
        PS_MADD(14, 16, 24)
        "ldc1 $f24,24(%[tn])\n"
        PS_MADD(0, 26, 18)
        "ldc1 $f18,32(%[tn])\n"
        PS_MADD(2, 26, 20)
        "ldc1 $f20,40(%[tn])\n"
        PS_MADD(4, 26, 22)
        "ldc1 $f22,48(%[tn])\n"
        PS_MADD(6, 26, 24)
        "ldc1 $f24,56(%[tn])\n"
        PS_MADD(8, 26, 18)
        "lw %[tc],8(%[v])\n"
        PS_MADD(10, 26, 20)
        "addu %[tc],%[tc],%[off]\n"
        "ldc1 $f16,16(%[w])\n"
        PS_MADD(12, 26, 22)
        "ldc1 $f18,0(%[tc])\n"
        PS_MADD(14, 26, 24)
        "ldc1 $f20,8(%[tc])\n"
        "ldc1 $f22,16(%[tc])\n"
        "ldc1 $f24,24(%[tc])\n"
        "lw %[tn],12(%[v])\n"
        "addu %[tn],%[tn],%[off]\n"
        "ldc1 $f26,24(%[w])\n"
        "addiu %[n],%[n],-2\n"
        "addiu %[v],%[v],8\n"
        "bnez %[n],1b\n"
        "addiu %[w],%[w],16\n"
        "sdc1 $f0,0(%[a])\n sdc1 $f2,8(%[a])\n sdc1 $f4,16(%[a])\n sdc1 $f6,24(%[a])\n"
        "sdc1 $f8,32(%[a])\n sdc1 $f10,40(%[a])\n sdc1 $f12,48(%[a])\n sdc1 $f14,56(%[a])\n"
        ".set pop\n"
        : [w] "+r"(w2), [v] "+r"(v), [n] "+r"(n), [tc] "=&r"(tc), [tn] "=&r"(tn)
        : [a] "r"(acc), [off] "r"(off)
        : "memory", PS_CLOBBER);
}

// FIR.PS set and FIR.F64 clear (pairs are register pairs), then a check of both kernels over
// several loop iterations, with SIGILL caught in case an FPU claims PS it does not run.
static int ps_check(void);
static void ps_init(void) {
    uint32_t fir;
    __asm__ volatile("cfc1 %0,$0" : "=r"(fir));
    if (!(fir >> 18 & 1) || (fir >> 22 & 1) || getenv("TV_NO_PS")) return;
    struct sigaction sa, old;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = ps_sigill;
    sigaction(SIGILL, &sa, &old);
    if (!sigsetjmp(ps_trap, 1)) g_ps = ps_check();
    for (int i = 0; i < 256; i++) i8f[i] = (float)(int8_t)i;
    sigaction(SIGILL, &old, NULL);
}

static int ps_check(void) {
    static float x[4][24] __attribute__((aligned(8))), y[2][24] __attribute__((aligned(8))), o[16] __attribute__((aligned(8)));
    static float w2[12] __attribute__((aligned(8))), acc[16] __attribute__((aligned(8)));
    const float *v[6] = {x[0], x[1], x[2], x[0], x[0], x[0]};
    for (int i = 0; i < 24; i++) {
        for (int r = 0; r < 4; r++) x[r][i] = (float)((r * 24 + i) % 37 - 13);
        y[0][i] = (float)(3 * i - 7); y[1][i] = (float)(i * i % 41 - 20);
    }
    ps_dot_4x2(x[0], x[1], x[2], x[3], y[0], y[1], 12, o);
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 2; c++) {
            float e = 0;
            for (int i = 0; i < 24; i++) e += x[r][i] * y[c][i];
            if (o[4 * r + 2 * c] + o[4 * r + 2 * c + 1] != e) return 0;
        }
    for (int j = 0; j < 3; j++) w2[2 * j] = w2[2 * j + 1] = (float)(j + 2);
    w2[6] = w2[7] = 0;              // padding to an even count, and the entries read past it
    for (int i = 0; i < 16; i++) acc[i] = (float)i;
    ps_wv16(w2, v, 4, acc, 0);
    for (int i = 0; i < 16; i++) {
        float e = (float)i;
        for (int j = 0; j < 3; j++) e += (float)(j + 2) * v[j][i];
        if (acc[i] != e) return 0;
    }
    for (int i = 0; i < 16; i++) acc[i] = (float)i;
    ps_wv16(w2, v, 4, acc, 32);
    for (int i = 0; i < 16; i++) {
        float e = (float)i;
        for (int j = 0; j < 3; j++) e += (float)(j + 2) * v[j][8 + i];
        if (acc[i] != e) return 0;
    }
    return 1;
}
#else
static void ps_init(void) {}
static void ps_dot_4x2(const float *x0, const float *x1, const float *x2, const float *x3, const float *y0,
                       const float *y1, int np, float *o) { (void)x0; (void)x1; (void)x2; (void)x3; (void)y0; (void)y1; (void)np; (void)o; }
static void ps_wv16(const float *w2, const float *const *v, int n, float *acc, int off) { (void)w2; (void)v; (void)n; (void)acc; (void)off; }
#endif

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

// The epilogue of a rows x cols tile (at most 4 x 8) in one go: all values first, then one store
// loop for the mode. Per element with the mode test, the conversion and the multiply-add each
// waiting on the last, it cost about 1 ns per multiply-add of a 128-long layer on a T23.
static inline void epi_tile(const tv_epilogue *e, void *out, size_t at, int N, const float *v, const float *scale,
                            const float *bias, int rows, int cols) {
    float y[32];
    for (int r = 0; r < rows; r++)
        for (int j = 0; j < cols; j++) y[r * 8 + j] = v[r * 8 + j] * scale[j] + bias[j];
    if (e->mode == TV_EPI_STORE) {
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < cols; j++) ((float *)out)[at + (size_t)r * N + j] = y[r * 8 + j];
    } else if (e->mode == TV_EPI_ADD) {
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < cols; j++) ((float *)out)[at + (size_t)r * N + j] += y[r * 8 + j];
    } else {
        const float inv = e->inv;
        int8_t q[32];
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < cols; j++) q[r * 8 + j] = tv_quant(y[r * 8 + j], inv);
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < cols; j++) ((int8_t *)out)[at + (size_t)r * N + j] = e->lut ? e->lut[q[r * 8 + j] + 128] : q[r * 8 + j];
    }
}

// Paired-single matmul: about 3.5 ns per multiply-add in place against 1.5 for the kernel with
// everything in L1, the rest is memory (T21N). Weights row-major int8, a block of 16 outputs
// converted to float per chunk of rows through a table (a converting loop cost more than the
// blocking saved); 4 x 8 output tiles whose output lines are prefetched before the kernel runs,
// so the epilogue does not wait on DDR for each store (it did: ~100 ns per output value).
static long linear_run_ps(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e) {
    const t31_linear *B = L->backend;
    const int K = L->K, N = L->N, N4 = (N + 3) & ~3, es = e->mode == TV_EPI_Q8 ? 1 : 4;
    const int tb = K >= 512 ? 128 : 64, nb = 16;     // best of a sweep on a T21N
    float *xf = tv_alloc((size_t)(tb + 4) * K * sizeof(float)), *wf = tv_alloc((size_t)(nb + 8) * K * sizeof(float));
    float v[32], o[16] __attribute__((aligned(8)));
    for (int t0 = 0; t0 < T; t0 += tb) {
        const int t1 = t0 + tb < T ? t0 + tb : T;
        for (size_t i = 0; i < (size_t)(t1 - t0) * K; i++) xf[i] = i8f[(uint8_t)x[(size_t)t0 * K + i]];
        for (int n0 = 0; n0 < N4; n0 += nb) {
            const int n1 = n0 + nb < N4 ? n0 + nb : N4;
            const int8_t *wb = B->w + (size_t)n0 * K;
            for (size_t i = 0; i < (size_t)(n1 - n0) * K; i++) wf[i] = i8f[(uint8_t)wb[i]];
            for (int t = t0; t < t1; t += 4) {
                const int rows = t1 - t < 4 ? t1 - t : 4;
                const float *xr[4];
                for (int r = 0; r < 4; r++) xr[r] = xf + (size_t)(t - t0 + (r < rows ? r : rows - 1)) * K;
                for (int n = n0; n < n1; n += 8) {
                    const int cols = (N - n < 8 ? N - n : 8), pairs = (n1 - n < 8 ? n1 - n : 8) / 2;
                    for (int r = 0; r < rows; r++)       // the stores below would wait on DDR otherwise
                        __builtin_prefetch((const char *)out + ((size_t)(t + r) * N + n) * es, 1, 0);
                    for (int c = 0; c < pairs; c++) {
                        const float *wr = wf + (size_t)(n - n0 + 2 * c) * K;
                        ps_dot_4x2(xr[0], xr[1], xr[2], xr[3], wr, wr + K, K / 2, o);
                        for (int r = 0; r < 4; r++)
                            for (int j = 0; j < 2; j++) v[r * 8 + 2 * c + j] = o[4 * r + 2 * j] + o[4 * r + 2 * j + 1];
                    }
                    epi_tile(e, out, (size_t)t * N + n, N, v, B->scale + n, L->bias + n, rows, cols);
                }
            }
        }
    }
    tv_free(xf); tv_free(wf);
    return 0;
}

#ifdef TV_MXU3
// MXU3 matmul (XBurst2): sr1macssb adds, to each of 16 int32 lanes, the 4 products of that lane's
// 4 weight bytes with 4 input bytes broadcast from word j of the input vector. Exact integer sums
// as in the plain path, and the same epilogue, so the output is the same. 4 input rows share each
// weight load, one sum register each.
#define MXU3_FN __attribute__((noinline))
static MXU3_FN void mm_mxu3_block(const int8_t *wb, const int8_t *x0, const int8_t *x1, const int8_t *x2, const int8_t *x3,
                                  int K, int32_t *acc) {
    v16i32 c0 = _mx512_sumz(0), c1 = _mx512_sumz(0), c2 = _mx512_sumz(0), c3 = _mx512_sumz(0);
    for (int k0 = 0; k0 < K; k0 += 64) {
        const v64i8 a0 = *(const v64i8 *)(x0 + k0), a1 = *(const v64i8 *)(x1 + k0);
        const v64i8 a2 = *(const v64i8 *)(x2 + k0), a3 = *(const v64i8 *)(x3 + k0);
        const int8_t *wk = wb + (size_t)(k0 / 4) * 64;
#define MXU3_MAC(j) do { const v64i8 w_ = *(const v64i8 *)(wk + (j) * 64); \
        c0 = _mx512_sr1macssb(c0, 0, w_, a0, j); c1 = _mx512_sr1macssb(c1, 0, w_, a1, j); \
        c2 = _mx512_sr1macssb(c2, 0, w_, a2, j); c3 = _mx512_sr1macssb(c3, 0, w_, a3, j); } while (0)
        MXU3_MAC(0); MXU3_MAC(1); MXU3_MAC(2); MXU3_MAC(3); MXU3_MAC(4); MXU3_MAC(5); MXU3_MAC(6); MXU3_MAC(7);
        MXU3_MAC(8); MXU3_MAC(9); MXU3_MAC(10); MXU3_MAC(11); MXU3_MAC(12); MXU3_MAC(13); MXU3_MAC(14); MXU3_MAC(15);
#undef MXU3_MAC
    }
    *(v16i32 *)acc = c0; *(v16i32 *)(acc + 16) = c1; *(v16i32 *)(acc + 32) = c2; *(v16i32 *)(acc + 48) = c3;
}

static long linear_run_mxu3(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e) {
    const t31_linear *B = L->backend;
    const int K = L->K, N = L->N;
    int32_t acc[64] __attribute__((aligned(64)));
    float v[32];
    for (int t0 = 0; t0 < T; t0 += 4) {
        const int rows = T - t0 < 4 ? T - t0 : 4;
        const int8_t *xr[4];
        for (int r = 0; r < 4; r++) xr[r] = x + (size_t)(t0 + (r < rows ? r : rows - 1)) * K;
        for (int n0 = 0; n0 < N; n0 += 16) {
            mm_mxu3_block(B->w + (size_t)(n0 / 16) * K * 16, xr[0], xr[1], xr[2], xr[3], K, acc);
            for (int h = 0; h < 16 && n0 + h < N; h += 8) {
                const int cols = N - n0 - h < 8 ? N - n0 - h : 8;
                for (int r = 0; r < rows; r++)
                    for (int j = 0; j < cols; j++) v[r * 8 + j] = (float)acc[r * 16 + h + j];
                epi_tile(e, out, (size_t)t0 * N + n0 + h, N, v, B->scale + n0 + h, L->bias + n0 + h, rows, cols);
            }
        }
    }
    return 0;
}
#endif

long tv_linear_run(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e) {
#ifdef TV_MXU3
    if (((const t31_linear *)L->backend)->mxu3) return linear_run_mxu3(L, x, T, out, e);
#endif
    if (g_ps && L->K % 8 == 0) return linear_run_ps(L, x, T, out, e);
    const t31_linear *B = L->backend;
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
}
#endif

// ---------------------------------------------------------------- attention
// Keys and values of a stack, grouped 4 positions x 4 dims per 16 bytes:
//   keys   [head][group][dim / 4][4 positions][4 dims]   one position per int32 lane
//   values [head][group][dim / 4][4 dims][4 positions]   one dim per int32 lane
// A query's 4 dims (or the weights of 4 positions) repeated in every lane then give, with
// dotps_h + dadds_w, the scores of 4 positions (or 4 dims of the weighted sum) per vector:
// no horizontal sums. Groups past T are zero.
#define ATT_TILE 64                 // queries per call of the kernels
#define ATT_CH 32                   // key groups per chunk (128 positions): keys, values and weights stay in L1

typedef struct {
    int T, heads, hd, G;            // G groups allocated per head
    int8_t *kp, *vp;                // MXU2 layout (above)
    int8_t *kr, *vr;                // plain C: [head][position][dim]
    int32_t *sc;                    // plain C: scores of a call's queries [ATT_TILE][T] (MXU3: [ATT_TILE][U])
    uint8_t kmax[TV_HEADS * TV_HEAD_DIM_MAX];   // largest |key| per head and dim over the positions put so far
    // MXU3 (head_dim 32), positions padded to U (a multiple of 64, zeros past T):
    int8_t *k3;                     // keys [head][U/16][8][16 positions][4 dims]
    int8_t *v3;                     // values [head][U/4][2][16 dims][4 positions]
    uint8_t *wb;                    // weights of a call's queries [ATT_TILE][U]
    int U;
} t31_attn;

static void *attn_create(int T, int heads, int head_dim) {
#ifdef TV_MXU2
    if (head_dim != 32) return NULL;    // the kernels are written for 32: other models keep the generic loop (MXU2 dots)
#endif
    t31_attn *a = tv_alloc(sizeof *a);
    a->T = T, a->heads = heads, a->hd = head_dim;
    a->G = (((T + 3) / 4 + 3) & ~3) + 4;
#ifdef TV_MXU2
    size_t size = (size_t)heads * a->G * head_dim * 4;
    a->kp = tv_alloc(size);
    a->vp = tv_alloc(size);
    memset(a->kp, 0, size);
    memset(a->vp, 0, size);
    a->kr = a->vr = NULL; a->sc = NULL;
#else
    size_t size = (size_t)heads * T * head_dim;
    a->kr = tv_alloc(size);
    a->vr = tv_alloc(size);
    a->sc = tv_alloc((size_t)ATT_TILE * T * sizeof(int32_t));
    a->kp = a->vp = NULL;
#endif
#ifdef TV_MXU3
    a->k3 = a->v3 = NULL; a->wb = NULL;
    if (head_dim == 32) {
        a->U = (T + 63) & ~63;
        size_t sz = (size_t)heads * a->U * head_dim;
        a->k3 = tv_alloc(sz); a->v3 = tv_alloc(sz);
        memset(a->k3, 0, sz); memset(a->v3, 0, sz);
        a->wb = tv_alloc((size_t)ATT_TILE * a->U);
        tv_free(a->sc);
        a->sc = tv_alloc((size_t)ATT_TILE * a->U * sizeof(int32_t));
    }
#endif
    return a;
}

static void attn_destroy(void *p) {
    t31_attn *a = p;
#ifdef TV_MXU3
    tv_free(a->k3); tv_free(a->v3); tv_free(a->wb);
#endif
    tv_free(a->kp); tv_free(a->vp); tv_free(a->kr); tv_free(a->vr); tv_free(a->sc); tv_free(a);
}

static void attn_put_kv(void *p, int t, const int8_t *k, const int8_t *v) {
    t31_attn *a = p;
    const int hd = a->hd;
    if (t == 0) memset(a->kmax, 0, sizeof a->kmax);     // a new set of keys
#ifndef TV_MXU2
    for (int h = 0; h < a->heads; h++) {
        memcpy(a->kr + ((size_t)h * a->T + t) * hd, k + h * hd, hd);
        memcpy(a->vr + ((size_t)h * a->T + t) * hd, v + h * hd, hd);
    }
#ifdef TV_MXU3
    if (a->k3)
        for (int h = 0; h < a->heads; h++) {
            int8_t *kb = a->k3 + (size_t)h * a->U * 32 + (size_t)(t / 16) * 512 + (t % 16) * 4;
            int8_t *vb = a->v3 + (size_t)h * a->U * 32 + (size_t)(t / 4) * 128 + t % 4;
            for (int d = 0; d < 32; d++) {
                kb[(d / 4) * 64 + d % 4] = k[h * 32 + d];
                vb[(d / 16) * 64 + (d % 16) * 4] = v[h * 32 + d];
            }
        }
#endif
    return;
#endif
    for (int h = 0; h < a->heads; h++) {
        size_t base = ((size_t)h * a->G + t / 4) * hd * 4;
        for (int d = 0; d < hd; d++) {
            int mag = abs(k[h * hd + d]);
            if (mag > a->kmax[h * hd + d]) a->kmax[h * hd + d] = (uint8_t)mag;
            a->kp[base + (d / 4) * 16 + (t % 4) * 4 + d % 4] = k[h * hd + d];
            a->vp[base + (d / 4) * 16 + (d % 4) * 4 + t % 4] = v[h * hd + d];
        }
    }
}

#ifdef TV_MXU2
// Plain C over the same layout (any head_dim; the reference for the MXU2 kernels).
static void attn_head_c(const t31_attn *a, int h, const int8_t *q, int q_stride, int rows, const uint8_t *lut, int lim,
                        int32_t *acc, int acc_stride, int32_t *sum) {
    const int hd = a->hd, T = a->T;
    const int8_t *kp = a->kp + (size_t)h * a->G * hd * 4, *vp = a->vp + (size_t)h * a->G * hd * 4;
    int32_t *sc = malloc((size_t)T * sizeof(int32_t));
    for (int r = 0; r < rows; r++) {
        const int8_t *qr = q + (size_t)r * q_stride + h * hd;
        int32_t *ar = acc + (size_t)r * acc_stride, m = INT32_MIN, total = 0;
        for (int t = 0; t < T; t++) {
            const int8_t *kg = kp + (size_t)(t / 4) * hd * 4 + (t % 4) * 4;
            int32_t x = 0;
            for (int d = 0; d < hd; d++) x += qr[d] * kg[(d / 4) * 16 + d % 4];
            sc[t] = x;
            if (x > m) m = x;
        }
        for (int d = 0; d < hd; d++) ar[d] = 0;
        for (int t = 0; t < T; t++) {
            uint32_t gap = (uint32_t)(m - sc[t]);
            int32_t w = gap < (uint32_t)lim ? lut[gap] : 0;
            if (!w) continue;
            const int8_t *vg = vp + (size_t)(t / 4) * hd * 4 + t % 4;
            for (int d = 0; d < hd; d++) ar[d] += w * vg[(d / 4) * 16 + (d % 4) * 4];
            total += w;
        }
        sum[r] = total;
    }
    free(sc);
}
#else
// Plain C (T21/T23, no SIMD). In float for the same reason as the matmul: a score sums
// head_dim <= 64 products of two int8 (< 2^24), and a weighted sum is exact while its weights
// (<= 127) times |v| (<= 128) total below 2^24, so with fewer than 1024 non-zero weights; a query
// with more takes an integer loop. Keys and values stay int8 (16 KB a head at 513 frames: as float
// they spill the 16 KB L1 and the 64 KB L2) and are converted to float a tile of positions at a
// time, each tile used by all the call's queries while it is in L1.
#define ATT_PT 32                   // positions per tile: 4 KB of floats at head_dim 32

#ifdef TV_MXU3
// MXU3 attention for head_dim 32, all in exact integers like the plain path below: scores with
// sr1macssb (16 positions x 4 dims per key vector, a query word broadcast), then the weighted sums
// over every position with sr1macsub (16 dims x 4 positions per value vector, 4 unsigned weights
// broadcast), zero weights included: denser than the plain path's list and still the same sums.
static __attribute__((noinline)) void att_scores_mxu3(const int8_t *kb, const int8_t *q0, const int8_t *q1, const int8_t *q2,
                                                      const int8_t *q3, int32_t *o, int stride) {
    v16i32 c0 = _mx512_sumz(0), c1 = _mx512_sumz(0), c2 = _mx512_sumz(0), c3 = _mx512_sumz(0);
    const v64i8 a0 = *(const v64i8 *)q0, a1 = *(const v64i8 *)q1, a2 = *(const v64i8 *)q2, a3 = *(const v64i8 *)q3;
#define ATT3_S(j) do { const v64i8 k_ = *(const v64i8 *)(kb + (j) * 64); \
    c0 = _mx512_sr1macssb(c0, 0, k_, a0, j); c1 = _mx512_sr1macssb(c1, 0, k_, a1, j); \
    c2 = _mx512_sr1macssb(c2, 0, k_, a2, j); c3 = _mx512_sr1macssb(c3, 0, k_, a3, j); } while (0)
    ATT3_S(0); ATT3_S(1); ATT3_S(2); ATT3_S(3); ATT3_S(4); ATT3_S(5); ATT3_S(6); ATT3_S(7);
#undef ATT3_S
    *(v16i32 *)o = c0; *(v16i32 *)(o + stride) = c1; *(v16i32 *)(o + 2 * stride) = c2; *(v16i32 *)(o + 3 * stride) = c3;
}

static __attribute__((noinline)) void att_wsum_mxu3(const int8_t *vh, int groups, const uint8_t *w0, const uint8_t *w1,
                                                    int32_t *o0, int32_t *o1) {
    v16i32 c0 = _mx512_sumz(0), c1 = _mx512_sumz(0), c2 = _mx512_sumz(0), c3 = _mx512_sumz(0);
    for (int g0 = 0; g0 < groups; g0 += 16) {
        const v64u8 a0 = *(const v64u8 *)(w0 + g0 * 4), a1 = *(const v64u8 *)(w1 + g0 * 4);
        const int8_t *vg = vh + (size_t)g0 * 128;
#define ATT3_W(j) do { const v64i8 v0_ = *(const v64i8 *)(vg + (j) * 128), v1_ = *(const v64i8 *)(vg + (j) * 128 + 64); \
    c0 = _mx512_sr1macsub(c0, 0, v0_, a0, j); c1 = _mx512_sr1macsub(c1, 0, v1_, a0, j); \
    c2 = _mx512_sr1macsub(c2, 0, v0_, a1, j); c3 = _mx512_sr1macsub(c3, 0, v1_, a1, j); } while (0)
        ATT3_W(0); ATT3_W(1); ATT3_W(2); ATT3_W(3); ATT3_W(4); ATT3_W(5); ATT3_W(6); ATT3_W(7);
        ATT3_W(8); ATT3_W(9); ATT3_W(10); ATT3_W(11); ATT3_W(12); ATT3_W(13); ATT3_W(14); ATT3_W(15);
#undef ATT3_W
    }
    *(v16i32 *)o0 = c0; *(v16i32 *)(o0 + 16) = c1; *(v16i32 *)o1 = c2; *(v16i32 *)(o1 + 16) = c3;
}

static void attn_head_mxu3(const t31_attn *a, int h, const int8_t *q, int q_stride, int rows, const uint8_t *lut, int lim,
                           int32_t *acc, int acc_stride, int32_t *sum) {
    const int T = a->T, U = a->U, blocks = (T + 15) / 16;
    const int8_t *kh = a->k3 + (size_t)h * U * 32, *vh = a->v3 + (size_t)h * U * 32;
    int32_t *sc = a->sc;
    uint8_t *wb = a->wb;
    int8_t qb[ATT_TILE + 4][64] __attribute__((aligned(64)));
    int32_t ob[2][32] __attribute__((aligned(64)));
    const uint64_t tq = tv_prof_time();
    for (int r = 0; r < rows + 3 && r < ATT_TILE + 4; r++) {
        memcpy(qb[r], q + (size_t)(r < rows ? r : rows - 1) * q_stride + h * 32, 32);
        memset(qb[r] + 32, 0, 32);
    }
    for (int r0 = 0; r0 < rows; r0 += 4) {
        const int s = r0 + 4 <= rows ? r0 : rows - 4 >= 0 ? rows - 4 : 0;     // a group of 4 inside the call
        const int8_t *q0 = qb[s], *q1 = qb[s + 1], *q2 = qb[s + 2], *q3 = qb[s + 3];
        for (int b = 0; b < blocks; b++) att_scores_mxu3(kh + (size_t)b * 512, q0, q1, q2, q3, sc + (size_t)s * U + b * 16, U);
    }
    const uint64_t tp = tv_prof_time();
    tv_prof[TV_P_ATTN_DOT] += tp - tq;
    for (int r = 0; r < rows; r++) {
        const int32_t *si = sc + (size_t)r * U;
        uint8_t *wr = wb + (size_t)r * U;
        int32_t m = INT32_MIN, total = 0;
        for (int u = 0; u < T; u++) if (si[u] > m) m = si[u];
        for (int u = 0; u < T; u++) {
            const uint32_t gap = (uint32_t)(m - si[u]), ok = gap < (uint32_t)lim;
            const int32_t w = lut[ok ? gap : 0] & -(int32_t)ok;
            wr[u] = (uint8_t)w;
            total += w;
        }
        memset(wr + T, 0, U - T);
        sum[r] = total;
    }
    for (int r = 0; r < rows; r += 2) {
        const int r1 = r + 1 < rows ? r + 1 : r;
        att_wsum_mxu3(vh, U / 4, wb + (size_t)r * U, wb + (size_t)r1 * U, ob[0], ob[1]);
        memcpy(acc + (size_t)r * acc_stride, ob[0], 32 * sizeof(int32_t));
        if (r1 != r) memcpy(acc + (size_t)r1 * acc_stride, ob[1], 32 * sizeof(int32_t));
    }
    tv_prof[TV_P_ATTN_PV] += tv_prof_time() - tp;
}
#endif

static void attn_head_plain(const t31_attn *a, int h, const int8_t *q, int q_stride, int rows, const uint8_t *lut, int lim,
                            int32_t *acc, int acc_stride, int32_t *sum) {
    const int hd = a->hd, T = a->T;
    const int8_t *kh = a->kr + (size_t)h * T * hd, *vh = a->vr + (size_t)h * T * hd;
    int32_t *sc = a->sc;
    float qf[ATT_TILE][TV_HEAD_DIM_MAX] __attribute__((aligned(8))), tf[ATT_PT][TV_HEAD_DIM_MAX] __attribute__((aligned(8)));
    float ac[ATT_TILE][TV_HEAD_DIM_MAX] __attribute__((aligned(8)));
    const int ps = g_ps && hd % 16 == 0;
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
#endif

#ifdef TV_MXU2
#define DPW __builtin_mxu2_dotps_w
#define ST4(p, v) (*(v4i32_ua *)(p) = (v))
#define LD4(p) (*(const v4i32_ua *)(p))

// The 8 dim groups of a query row (head_dim 32), each repeated in the 4 lanes.
#define ATT_QREPS(x, q) \
    v16i8 x##lo = LDB(q), x##hi = LDB((q) + 16); \
    const v16i8 x##0 = (v16i8)__builtin_mxu2_repi_w((v4i32)x##lo, 0), x##1 = (v16i8)__builtin_mxu2_repi_w((v4i32)x##lo, 1), \
                x##2 = (v16i8)__builtin_mxu2_repi_w((v4i32)x##lo, 2), x##3 = (v16i8)__builtin_mxu2_repi_w((v4i32)x##lo, 3), \
                x##4 = (v16i8)__builtin_mxu2_repi_w((v4i32)x##hi, 0), x##5 = (v16i8)__builtin_mxu2_repi_w((v4i32)x##hi, 1), \
                x##6 = (v16i8)__builtin_mxu2_repi_w((v4i32)x##hi, 2), x##7 = (v16i8)__builtin_mxu2_repi_w((v4i32)x##hi, 3)

// Scores of 2 queries against the 2 key groups at kk: a0/a1 = query a, b0/b1 = query b, one lane
// per position. k0/k1 hold the step being multiplied; the next step's vectors are loaded between
// the products and their accumulation, so neither waits on a load or on a product.
#define ATT_DG(j, ACC, nk0, nk1) \
    h0 = DOT(qa##j, k0); h1 = DOT(qa##j, k1); h2 = DOT(qb##j, k0); h3 = DOT(qb##j, k1); \
    k0 = LDB(nk0); k1 = LDB(nk1); \
    ACC(a0, h0, ea); ACC(a1, h1, ea); ACC(b0, h2, eb); ACC(b1, h3, eb)
#define ATT_SCORES(FIRST, REST) \
    ATT_DG(0, FIRST, kk + 16, kk + 144); ATT_DG(1, REST, kk + 32, kk + 160); ATT_DG(2, REST, kk + 48, kk + 176); \
    ATT_DG(3, REST, kk + 64, kk + 192); ATT_DG(4, REST, kk + 80, kk + 208); ATT_DG(5, REST, kk + 96, kk + 224); \
    ATT_DG(6, REST, kk + 112, kk + 240); ATT_DG(7, REST, kk + 256, kk + 384)
// The same scores through int16 lanes: a lane holds a position's products over 2 of every 4 dims,
// summed over 4 dim groups (8 products) before it is widened, twice. Exact for a query whose
// |q[d]| * max|k[d]| over those 8 dims fits int16 (att_q16 checks; about 99% of queries do), and
// 1 cycle per 16 products instead of 3. c0/c1/d0/d1: int16 partials of a0/a1/b0/b1.
#define ATT_DG16(j, OP, nk0, nk1) \
    OP(c0, qa##j, k0); OP(d0, qb##j, k0); k0 = LDB(nk0); OP(c1, qa##j, k1); OP(d1, qb##j, k1); k1 = LDB(nk1)
#define ATT_S16(c, q, k) c = DOT(q, k)
#define ATT_A16(c, q, k) c = DAH(c, q, k)
#define ATT_SCORES16(W1, W2) \
    ATT_DG16(0, ATT_S16, kk + 16, kk + 144); ATT_DG16(1, ATT_A16, kk + 32, kk + 160); \
    ATT_DG16(2, ATT_A16, kk + 48, kk + 176); ATT_DG16(3, ATT_A16, kk + 64, kk + 192); \
    W1(a0, c0, ea); W1(a1, c1, ea); W1(b0, d0, eb); W1(b1, d1, eb); \
    ATT_DG16(4, ATT_S16, kk + 80, kk + 208); ATT_DG16(5, ATT_A16, kk + 96, kk + 224); \
    ATT_DG16(6, ATT_A16, kk + 112, kk + 240); ATT_DG16(7, ATT_A16, kk + 256, kk + 384); \
    W2(a0, c0, ea); W2(a1, c1, ea); W2(b0, d0, eb); W2(b1, d1, eb)

// 1 if the int16 kernel is exact for this query (head_dim 32): every lane of both runs stays within int16.
static int att_q16(const int8_t *q, const uint8_t *kmax) {
    for (int run = 0; run < 2; run++)
        for (int c = 0; c < 2; c++) {
            int bound = 0;
            for (int dg = 4 * run; dg < 4 * run + 4; dg++)
                bound += abs(q[4 * dg + 2 * c]) * kmax[4 * dg + 2 * c] + abs(q[4 * dg + 2 * c + 1]) * kmax[4 * dg + 2 * c + 1];
            if (bound > 32767) return 0;
        }
    return 1;
}

#define ATT_SET(a, h, e) a = DPW(h, one)
#define ATT_ADD(a, h, e) a = DAW(a, h, one)
#define ATT_SUB0(a, h, e) a = __builtin_mxu2_dsubs_w(e, h, one)
#define ATT_SUB(a, h, e) a = __builtin_mxu2_dsubs_w(a, h, one)

// Lane masks for the 8 positions from t0: `valid` where t < T, else `invalid`.
static inline void att_masks(int32_t *m, int t0, int T, int32_t valid, int32_t invalid) {
    for (int i = 0; i < 8; i++) m[i] = t0 + i < T ? valid : invalid;
}

// Pass 1: mx[r] = the largest score of query r over all positions. Leaf function: vector
// registers do not survive calls on this toolchain.
static TV_KERNEL_FN void attn_max_mxu2(const t31_attn *a, int h, const int8_t *q, int q_stride, int rows, const uint8_t *q16, int32_t *mx) {
    const v8i16 one = ONE_H;
    const int T = a->T, groups = (T + 3) / 4;
    const int8_t *kp = a->kp + (size_t)h * a->G * 128;
    int32_t best[ATT_TILE + 2][4] __attribute__((aligned(16))), mask[8] __attribute__((aligned(16)));
    const v4i32 lowest = __builtin_mxu2_mfcpu_w(INT32_MIN);
    for (int r = 0; r < rows + 1; r++) ST4(best[r], lowest);
    for (int g0 = 0; g0 < groups; g0 += ATT_CH) {
        const int last = g0 + ATT_CH >= groups, gn = last ? groups - g0 : ATT_CH;
        const int iters = (gn + 1) / 2, plain = last ? iters - 1 : iters;
        if (last) att_masks(mask, (g0 + 2 * plain) * 4, T, INT32_MAX, INT32_MIN);
        for (int r = 0; r < rows; r += 2) {
            const int8_t *q0 = q + (size_t)r * q_stride + h * 32, *q1 = r + 1 < rows ? q0 + q_stride : q0;
            ATT_QREPS(qa, q0);
            ATT_QREPS(qb, q1);
            v4i32 ma = LD4(best[r]), mb = LD4(best[r + 1]), a0, a1, b0, b1;
            const int8_t *kk = kp + (size_t)g0 * 128;
            v16i8 k0 = LDB(kk), k1 = LDB(kk + 128);
            v8i16 h0, h1, h2, h3;
            if (q16[r / 2]) {
                v8i16 c0, c1, d0, d1;
                for (int i = 0; i < plain; i++, kk += 256) {
                    ATT_SCORES16(ATT_SET, ATT_ADD);
                    ma = __builtin_mxu2_maxs_w(ma, a0); mb = __builtin_mxu2_maxs_w(mb, b0);
                    ma = __builtin_mxu2_maxs_w(ma, a1); mb = __builtin_mxu2_maxs_w(mb, b1);
                }
            } else {
                for (int i = 0; i < plain; i++, kk += 256) {
                    ATT_SCORES(ATT_SET, ATT_ADD);
                    ma = __builtin_mxu2_maxs_w(ma, a0); mb = __builtin_mxu2_maxs_w(mb, b0);
                    ma = __builtin_mxu2_maxs_w(ma, a1); mb = __builtin_mxu2_maxs_w(mb, b1);
                }
            }
            if (last) {                                 // positions past T must not count
                const v4i32 m0 = LD4(mask), m1 = LD4(mask + 4);
                ATT_SCORES(ATT_SET, ATT_ADD);
                ma = __builtin_mxu2_maxs_w(ma, __builtin_mxu2_mins_w(a0, m0)); mb = __builtin_mxu2_maxs_w(mb, __builtin_mxu2_mins_w(b0, m0));
                ma = __builtin_mxu2_maxs_w(ma, __builtin_mxu2_mins_w(a1, m1)); mb = __builtin_mxu2_maxs_w(mb, __builtin_mxu2_mins_w(b1, m1));
            }
            ST4(best[r], ma); ST4(best[r + 1], mb);
        }
    }
    for (int r = 0; r < rows; r++) {
        int32_t m = best[r][0];
        for (int i = 1; i < 4; i++) m = best[r][i] > m ? best[r][i] : m;
        mx[r] = m;
    }
}

// Pass 2a (leaf): scores of 2 queries against `plain` pairs of key groups (+ one masked pair when
// mask is set), turned into the addresses of their table entries: lut + min(max - score, lim).
// ea/eb = lut + the query's max, ez = lut + lim (the shared zero entry).
static TV_KERNEL_FN void attn_entries_mxu2(const int8_t *kk, const int8_t *q0, const int8_t *q1, int32_t ea_, int32_t eb_, int32_t ez_,
                                                        int plain, const int32_t *mask, int q16, int32_t *oa, int32_t *ob) {
    const v8i16 one = ONE_H;
    ATT_QREPS(qa, q0);
    ATT_QREPS(qb, q1);
    const v4i32 ea = __builtin_mxu2_mfcpu_w(ea_), eb = __builtin_mxu2_mfcpu_w(eb_), ez = __builtin_mxu2_mfcpu_w(ez_);
    v4i32 a0, a1, b0, b1;
    v16i8 k0 = LDB(kk), k1 = LDB(kk + 128);
    v8i16 h0, h1, h2, h3;
    if (q16) {
        v8i16 c0, c1, d0, d1;
        for (int i = 0; i < plain; i++, kk += 256, oa += 8, ob += 8) {
            ATT_SCORES16(ATT_SUB0, ATT_SUB);            // e - score
            a0 = __builtin_mxu2_mins_w(a0, ez); b0 = __builtin_mxu2_mins_w(b0, ez); a1 = __builtin_mxu2_mins_w(a1, ez); b1 = __builtin_mxu2_mins_w(b1, ez);
            ST4(oa, a0); ST4(ob, b0); ST4(oa + 4, a1); ST4(ob + 4, b1);
        }
    } else {
        for (int i = 0; i < plain; i++, kk += 256, oa += 8, ob += 8) {
            ATT_SCORES(ATT_SUB0, ATT_SUB);
            a0 = __builtin_mxu2_mins_w(a0, ez); b0 = __builtin_mxu2_mins_w(b0, ez); a1 = __builtin_mxu2_mins_w(a1, ez); b1 = __builtin_mxu2_mins_w(b1, ez);
            ST4(oa, a0); ST4(ob, b0); ST4(oa + 4, a1); ST4(ob + 4, b1);
        }
    }
    if (mask) {                                         // positions past T get the zero entry
        const v4i32 m0 = LD4(mask), m1 = LD4(mask + 4);
        ATT_SCORES(ATT_SUB0, ATT_SUB);
#define ATT_TAIL(d, m) __builtin_mxu2_mins_w(__builtin_mxu2_maxs_w(d, m), ez)
        ST4(oa, ATT_TAIL(a0, m0)); ST4(ob, ATT_TAIL(b0, m0));
        ST4(oa + 4, ATT_TAIL(a1, m1)); ST4(ob + 4, ATT_TAIL(b1, m1));
#undef ATT_TAIL
    }
}

// Pass 2b (leaf): ar/br[32] += weights . values over `quads` x 16 positions for 2 queries, and
// ta/tb[4] += the weights (lane sums). A weight quad repeated in every lane against
// [4 dims][4 positions] gives 4 dims per vector.
#define ATT_VPAIR(next, NEXT_W, A0, A1, B0, B1) \
    t0 = DOT(wa, v0); t1 = DOT(wb, v0); t2 = DOT(wa, v1); t3 = DOT(wb, v1); \
    NEXT_W; v0 = LDB(vv + (next)); v1 = LDB(vv + (next) + 16); \
    A0 = DAW(A0, t0, one); B0 = DAW(B0, t1, one); A1 = DAW(A1, t2, one); B1 = DAW(B1, t3, one)
#define ATT_W(i) wa = (v16i8)__builtin_mxu2_repi_w(wva, i); wb = (v16i8)__builtin_mxu2_repi_w(wvb, i)
// One group of 4 positions; the weights of the next group are set up behind the last products.
#define ATT_VGROUP(NEXT_W) \
    ATT_VPAIR(32, , A0, A1, B0, B1); ATT_VPAIR(64, , A2, A3, B2, B3); ATT_VPAIR(96, , A4, A5, B4, B5); ATT_VPAIR(128, NEXT_W, A6, A7, B6, B7); vv += 128

static TV_KERNEL_FN void attn_wv_mxu2(const int8_t *vv, const uint8_t *wa8, const uint8_t *wb8, int quads, int32_t *ar, int32_t *br,
                                                   int32_t *ta, int32_t *tb) {
    const v8i16 one = ONE_H;
    {
        const v16i8 ones = (v16i8)__builtin_mxu2_li_b(1);
        v8i16 sa = DOT(LDB(wa8), ones), sb = DOT(LDB(wb8), ones);     // 16 x 127 per lane at most over a chunk
        for (int j = 1; j < quads; j++) {
            sa = DAH(sa, LDB(wa8 + 16 * j), ones);
            sb = DAH(sb, LDB(wb8 + 16 * j), ones);
        }
        ST4(ta, DAW(LD4(ta), sa, one));
        ST4(tb, DAW(LD4(tb), sb, one));
    }
    v4i32 A0 = LD4(ar), A1 = LD4(ar + 4), A2 = LD4(ar + 8), A3 = LD4(ar + 12), A4 = LD4(ar + 16), A5 = LD4(ar + 20), A6 = LD4(ar + 24), A7 = LD4(ar + 28);
    v4i32 B0 = LD4(br), B1 = LD4(br + 4), B2 = LD4(br + 8), B3 = LD4(br + 12), B4 = LD4(br + 16), B5 = LD4(br + 20), B6 = LD4(br + 24), B7 = LD4(br + 28);
    v16i8 v0 = LDB(vv), v1 = LDB(vv + 16), wa, wb;
    v8i16 t0, t1, t2, t3;
    for (int j = 0; j < quads; j++) {
        const v4i32 wva = (v4i32)LDB(wa8 + 16 * j), wvb = (v4i32)LDB(wb8 + 16 * j);
        ATT_W(0);
        ATT_VGROUP(ATT_W(1)); ATT_VGROUP(ATT_W(2)); ATT_VGROUP(ATT_W(3)); ATT_VGROUP();
    }
    ST4(ar, A0); ST4(ar + 4, A1); ST4(ar + 8, A2); ST4(ar + 12, A3); ST4(ar + 16, A4); ST4(ar + 20, A5); ST4(ar + 24, A6); ST4(ar + 28, A7);
    ST4(br, B0); ST4(br + 4, B1); ST4(br + 8, B2); ST4(br + 12, B3); ST4(br + 16, B4); ST4(br + 20, B5); ST4(br + 24, B6); ST4(br + 28, B7);
}

// Pass 2: per chunk of keys, first the weights of every query (keys and the weight table in
// L1), then weights . values (values and the sums in L1). acc [ATT_TILE + 1][32] and
// wts [ATT_TILE + 1][ATT_WROW] are scratch with a spare row for an odd query count.
#define ATT_WROW (ATT_CH * 4 + 16)
static void attn_pv_mxu2(const t31_attn *a, int h, const int8_t *q, int q_stride, int rows, const uint8_t *q16, const int32_t *mx, const uint8_t *lut,
                         int lim, int32_t *acc, uint8_t *wts, int32_t *sum) {
    const int T = a->T, groups = (T + 3) / 4;
    const int8_t *kp = a->kp + (size_t)h * a->G * 128, *vp = a->vp + (size_t)h * a->G * 128;
    int32_t total[ATT_TILE + 2][4] __attribute__((aligned(16))), mask[8] __attribute__((aligned(16)));
    int32_t pa[ATT_CH * 4 + 8] __attribute__((aligned(16))), pb[ATT_CH * 4 + 8] __attribute__((aligned(16)));
    const int32_t zero_entry = (int32_t)(intptr_t)(lut + lim);
    memset(total, 0, sizeof total);
    memset(acc, 0, (size_t)(rows + 1) * 32 * sizeof(int32_t));
    for (int g0 = 0; g0 < groups; g0 += ATT_CH) {
        const int last = g0 + ATT_CH >= groups, gn = last ? groups - g0 : ATT_CH;
        const int iters = (gn + 1) / 2, plain = last ? iters - 1 : iters, quads = (iters + 1) / 2, n = iters * 8;
        if (last) att_masks(mask, (g0 + 2 * plain) * 4, T, 0, zero_entry);
        for (int r = 0; r < rows; r += 2) {
            const int8_t *q0 = q + (size_t)r * q_stride + h * 32, *q1 = r + 1 < rows ? q0 + q_stride : q0;
            attn_entries_mxu2(kp + (size_t)g0 * 128, q0, q1, (int32_t)(intptr_t)lut + mx[r], (int32_t)(intptr_t)lut + mx[r + 1 < rows ? r + 1 : r],
                              zero_entry, plain, last ? mask : NULL, q16[r / 2], pa, pb);
            uint8_t *wa8 = wts + (size_t)r * ATT_WROW, *wb8 = wa8 + ATT_WROW;
            for (int t = 0; t < n; t += 4) {
                const uint8_t *e0 = (const uint8_t *)(intptr_t)pa[t], *e1 = (const uint8_t *)(intptr_t)pa[t + 1];
                const uint8_t *e2 = (const uint8_t *)(intptr_t)pa[t + 2], *e3 = (const uint8_t *)(intptr_t)pa[t + 3];
                const uint8_t *f0 = (const uint8_t *)(intptr_t)pb[t], *f1 = (const uint8_t *)(intptr_t)pb[t + 1];
                const uint8_t *f2 = (const uint8_t *)(intptr_t)pb[t + 2], *f3 = (const uint8_t *)(intptr_t)pb[t + 3];
                uint8_t x0 = *e0, x1 = *e1, x2 = *e2, x3 = *e3, y0 = *f0, y1 = *f1, y2 = *f2, y3 = *f3;
                wa8[t] = x0; wa8[t + 1] = x1; wa8[t + 2] = x2; wa8[t + 3] = x3;
                wb8[t] = y0; wb8[t + 1] = y1; wb8[t + 2] = y2; wb8[t + 3] = y3;
            }
            if (n & 8) memset(wa8 + n, 0, 8), memset(wb8 + n, 0, 8);    // the values loop takes 16 positions at a time
        }
        for (int r = 0; r < rows; r += 2)
            attn_wv_mxu2(vp + (size_t)g0 * 128, wts + (size_t)r * ATT_WROW, wts + (size_t)(r + 1) * ATT_WROW, quads, acc + (size_t)r * 32,
                         acc + (size_t)(r + 1) * 32, total[r], total[r + 1]);
    }
    for (int r = 0; r < rows; r++) sum[r] = total[r][0] + total[r][1] + total[r][2] + total[r][3];
}

// y[r][d] = (float)acc[r][d] * f[r], 32 dims.
static __attribute__((noinline)) void attn_scale_mxu2(const int32_t *acc, const float *f, int rows, float *y, int y_stride) {
    for (int r = 0; r < rows; r++) {
        const int32_t *ar = acc + (size_t)r * 32;
        float *yr = y + (size_t)r * y_stride;
        const v4f32 fv = __builtin_mxu2_mffpu_w(f[r]);
        v4f32 c0 = tv_vcvtssw(LD4(ar)), c1 = tv_vcvtssw(LD4(ar + 4)), c2 = tv_vcvtssw(LD4(ar + 8)), c3 = tv_vcvtssw(LD4(ar + 12));
        v4f32 c4 = tv_vcvtssw(LD4(ar + 16)), c5 = tv_vcvtssw(LD4(ar + 20)), c6 = tv_vcvtssw(LD4(ar + 24)), c7 = tv_vcvtssw(LD4(ar + 28));
        c0 = __builtin_mxu2_fmul_w(c0, fv); c1 = __builtin_mxu2_fmul_w(c1, fv); c2 = __builtin_mxu2_fmul_w(c2, fv); c3 = __builtin_mxu2_fmul_w(c3, fv);
        c4 = __builtin_mxu2_fmul_w(c4, fv); c5 = __builtin_mxu2_fmul_w(c5, fv); c6 = __builtin_mxu2_fmul_w(c6, fv); c7 = __builtin_mxu2_fmul_w(c7, fv);
        *(v4f32_ua *)yr = c0; *(v4f32_ua *)(yr + 4) = c1; *(v4f32_ua *)(yr + 8) = c2; *(v4f32_ua *)(yr + 12) = c3;
        *(v4f32_ua *)(yr + 16) = c4; *(v4f32_ua *)(yr + 20) = c5; *(v4f32_ua *)(yr + 24) = c6; *(v4f32_ua *)(yr + 28) = c7;
    }
}
#endif

static void attn_run(void *p, const int8_t *q, int rows, const uint8_t *lut, int lim, float s_v, float *y) {
    const t31_attn *a = p;
    const int hd = a->hd, C = a->heads * hd;
    int32_t *acc = tv_alloc((size_t)(ATT_TILE + 1) * hd * sizeof(int32_t));
#ifdef TV_MXU2
    uint8_t *wts = tv_alloc((size_t)(ATT_TILE + 1) * ATT_WROW);
#endif
    int32_t mx[ATT_TILE + 1], sum[ATT_TILE + 1];
    float f[ATT_TILE];
    (void)mx; (void)f;
    for (int r0 = 0; r0 < rows; r0 += ATT_TILE) {
        const int n = rows - r0 < ATT_TILE ? rows - r0 : ATT_TILE;
        const int8_t *qt = q + (size_t)r0 * C;
        for (int h = 0; h < a->heads; h++) {
            float *yh = y + (size_t)r0 * C + h * hd;
#ifdef TV_MXU2
            if (hd == 32) {
                uint64_t t0 = tv_prof_time();
                uint8_t q16[ATT_TILE / 2 + 1];              // per pair of queries: both exact in int16 lanes
                for (int r = 0; r < n; r += 2)
                    q16[r / 2] = att_q16(qt + (size_t)r * C + h * 32, a->kmax + h * 32) &&
                                 att_q16(qt + (size_t)(r + 1 < n ? r + 1 : r) * C + h * 32, a->kmax + h * 32);
                attn_max_mxu2(a, h, qt, C, n, q16, mx);
                uint64_t t1 = tv_prof_time();
                attn_pv_mxu2(a, h, qt, C, n, q16, mx, lut, lim, acc, wts, sum);
#ifdef TV_KERNEL_CHECK
                {
                    static long reported;
                    int32_t *ref = malloc((size_t)n * hd * sizeof(int32_t)), rsum[ATT_TILE];
                    attn_head_c(a, h, qt, C, n, lut, lim, ref, hd, rsum);
                    for (int r = 0; r < n; r++)
                        if ((rsum[r] != sum[r] || memcmp(ref + (size_t)r * hd, acc + (size_t)r * hd, hd * sizeof(int32_t))) && reported++ < 10)
                            fprintf(stderr, "ATTENTION CHECK: T %d head %d row %d (of %d): sum %d ref %d, acc[0] %d ref %d\n", a->T, h, r0 + r, rows,
                                    (int)sum[r], (int)rsum[r], (int)acc[(size_t)r * hd], (int)ref[(size_t)r * hd]);
                    free(ref);
                }
#endif
                for (int r = 0; r < n; r++) f[r] = s_v / (float)sum[r];
                attn_scale_mxu2(acc, f, n, yh, C);
                uint64_t t2 = tv_prof_time();
                tv_prof[TV_P_ATTN_DOT] += t1 - t0;
                tv_prof[TV_P_ATTN_PV] += t2 - t1;
                continue;
            }
#endif
            uint64_t t0 = tv_prof_time();
#ifdef TV_MXU2
            attn_head_c(a, h, qt, C, n, lut, lim, acc, hd, sum);
#else
#ifdef TV_MXU3
            if (a->k3) attn_head_mxu3(a, h, qt, C, n, lut, lim, acc, hd, sum);
            else
#endif
            attn_head_plain(a, h, qt, C, n, lut, lim, acc, hd, sum);
            t0 = tv_prof_time();
#endif
            for (int r = 0; r < n; r++)
                for (int d = 0; d < hd; d++) yh[(size_t)r * C + d] = (float)acc[(size_t)r * hd + d] * (s_v / (float)sum[r]);
            tv_prof[TV_P_ATTN_PV] += tv_prof_time() - t0;
        }
    }
    tv_free(acc);
#ifdef TV_MXU2
    tv_free(wts);
#endif
}

static const tv_attn_ops attn_ops = {attn_create, attn_destroy, attn_put_kv, attn_run};

void tv_parallel2(void (*fn)(void *), void *a, void *b) { fn(a); fn(b); }

void tv_dot_rows_i8(const int8_t *x, const int8_t *W, int N, int K, int32_t *out) {
    int n = 0;
    for (; n + 4 <= N; n += 4) dot_1x4(x, W + (size_t)n * K, K, out + n);
    for (; n < N; n++) out[n] = dot1(x, W + (size_t)n * K, K);
}
