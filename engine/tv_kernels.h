// Compute kernels behind the engine. Two backends with identical integer results:
//   kernels/           the production backend: generic.c (portable) plus one instruction-set
//                      file per build target (kernels/kern.h)
//   tv_kernels_ref.c   portable C; emulates the S3 QACC (20-bit saturating lanes), for tvhost
//   (the ESP32-S3 PIE backend lives in the upstream repo, ngxson/tiny-voca-esp32s3)
#pragma once
#include "tv.h"

#ifdef __cplusplus
extern "C" {
#endif

// 16-byte aligned, with at least 64 bytes of readable slack after n (kernels over-read).
void *tv_alloc(size_t n);
void tv_free(void *p);

void tv_kernels_init(void);
int tv_paired_single(void);         // XBurst1 paired single usable (after tv_kernels_init)
// Per-linear preparation after loading (e.g. packing QACC preloads). Returns 0 on success.
int tv_linear_prepare(tv_linear *L);
void tv_linear_release(tv_linear *L);

// What happens to each output y = acc * (L->in_scale * L->ws[n]) + L->bias[n]:
enum { TV_EPI_STORE,        // out (float*)[t][n] = y
       TV_EPI_ADD,          // out (float*)[t][n] += y            (residual stream)
       TV_EPI_Q8 };         // out (int8_t*)[t][n] = lut[q + 128] or q, q = round(y * inv) clamped to +-127
typedef struct {
    int mode;
    float inv;
    const int8_t *lut;
} tv_epilogue;

// acc = sum_k x[t][k] * w[n][k] with QACC semantics (per-chunk preload, 20-bit lanes), then the
// epilogue. x: [T][K] rows, K % 32 == 0. Returns the number of saturated lanes seen (must be 0).
long tv_linear_run(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e);

// The engine's float -> int8 rounding (half to even), shared by both backends.
static inline int8_t tv_quant(float x, float inv) {
    float q = x * inv;
    q = q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q;
    // q + 1.5 * 2^23 holds round(q) in its low mantissa bits: read them instead of a float->int
    // conversion (slow on XBurst1). Same value as (int32_t)(q + 12582912.0f) - 12582912.
    union { float f; int32_t i; } u = {q + 12582912.0f};
    return (int8_t)(u.i - 0x4B400000);
}

static inline void tv_epilogue_put(const tv_epilogue *e, void *out, size_t at, float y) {
    if (e->mode == TV_EPI_STORE) ((float *)out)[at] = y;
    else if (e->mode == TV_EPI_ADD) ((float *)out)[at] += y;
    else {
        int8_t q = tv_quant(y, e->inv);
        ((int8_t *)out)[at] = e->lut ? e->lut[q + 128] : q;
    }
}

// Runs fn(a) and fn(b), on the two cores where there are two. fn must not call tv_linear_run.
void tv_parallel2(void (*fn)(void *), void *a, void *b);

// Exact int32 dot products: out[n] = sum_k x[k] * W[n*K + k]. K % 16 == 0.
void tv_dot_rows_i8(const int8_t *x, const int8_t *W, int N, int K, int32_t *out);

#ifdef TV_MXU2
// Rules for MXU2 code on the T31 with this GCC (each one was a wrong result or a 2x slowdown):
// - Vector registers do not survive a function call, and GCC assumes they do: MXU2 code lives in
//   leaf functions, with no calls (not even a memcpy GCC makes out of a copy loop) while vectors
//   are live.
// - GCC's instruction schedulers hoist loads and products far ahead of their uses, which runs a
//   kernel out of the 32 vector registers and spills its accumulators: schedulers off, and the
//   source order is the schedule (the core is in-order with 4-16 cycle latencies: write level by
//   level so that nothing sits right behind its producer).
// - madd.s and fmadd_w are fused, and GCC merges a * b + c into them: a vector loop must use
//   the same fused operations as the scalar code it replaces to give the same bits.
#define TV_KERNEL_FN __attribute__((noinline, optimize("no-schedule-insns", "no-schedule-insns2", "no-tree-loop-distribute-patterns")))

#include <mxu2.h>
// Float <-> int32 conversions. A bench T10L converts lane 2 wrongly every time (a stray high
// bit; its other lanes, and a T20, T30 and T31, are right): tv_kernels_init tests every lane and
// sets tv_cvt_bad, and a bad lane is redone on the FPU. Elsewhere one predictable branch.
extern unsigned tv_cvt_bad;         // bit l: lane l converts wrongly
typedef union { v4f32 f; v4i32 i; float s[4]; int32_t w[4]; } tv_v4u;
static inline __attribute__((always_inline)) int32_t tv_fpu_cvt_ws(float x) {     // round to nearest, as vcvtsws
    int32_t r;
    __asm__("cvt.w.s %1, %1\n\tmfc1 %0, %1" : "=r"(r), "+f"(x));
    return r;
}
static inline __attribute__((always_inline)) int32_t tv_fpu_trunc_ws(float x) {
    int32_t r;
    __asm__("trunc.w.s %1, %1\n\tmfc1 %0, %1" : "=r"(r), "+f"(x));
    return r;
}
static inline __attribute__((always_inline)) float tv_fpu_cvt_sw(int32_t i) {
    float r;
    __asm__("mtc1 %1, %0\n\tcvt.s.w %0, %0" : "=&f"(r) : "r"(i));
    return r;
}
static inline __attribute__((always_inline)) v4i32 tv_vcvtsws(v4f32 x) {
    v4i32 r = __builtin_mxu2_vcvtsws(x);
    if (__builtin_expect(tv_cvt_bad != 0, 0)) {
        tv_v4u a = {.f = x}, b = {.i = r};
        for (int l = 0; l < 4; l++) if (tv_cvt_bad >> l & 1) b.w[l] = tv_fpu_cvt_ws(a.s[l]);
        r = b.i;
    }
    return r;
}
static inline __attribute__((always_inline)) v4i32 tv_vtruncsws(v4f32 x) {
    v4i32 r = __builtin_mxu2_vtruncsws(x);
    if (__builtin_expect(tv_cvt_bad != 0, 0)) {
        tv_v4u a = {.f = x}, b = {.i = r};
        for (int l = 0; l < 4; l++) if (tv_cvt_bad >> l & 1) b.w[l] = tv_fpu_trunc_ws(a.s[l]);
        r = b.i;
    }
    return r;
}
static inline __attribute__((always_inline)) v4f32 tv_vcvtssw(v4i32 x) {
    v4f32 r = __builtin_mxu2_vcvtssw(x);
    if (__builtin_expect(tv_cvt_bad != 0, 0)) {
        tv_v4u a = {.i = x}, b = {.f = r};
        for (int l = 0; l < 4; l++) if (tv_cvt_bad >> l & 1) b.s[l] = tv_fpu_cvt_sw(a.w[l]);
        r = b.f;
    }
    return r;
}
#endif

// Optional fast attention, installed by a backend in tv_kernels_init (NULL: the generic two-pass
// loop in tv.c over tv_dot_rows_i8). The backend keeps the int8 keys and values of one stack in
// its own layout. Results are the same integers, so the output is identical.
typedef struct {
    void *(*create)(int T, int heads, int head_dim);
    void (*destroy)(void *a);
    // keys and values [heads * head_dim] of position t (every t < T before run)
    void (*put_kv)(void *a, int t, const int8_t *k, const int8_t *v);
    // queries q[rows][C] (C = heads * head_dim) -> y[rows][C] = sum_k w * v * (s_v / sum_k w) per head,
    // w = lut[row max - score] for gaps below lim, else 0. lut[lim] must be readable and 0.
    void (*run)(void *a, const int8_t *q, int rows, const uint8_t *lut, int lim, float s_v, float *y);
} tv_attn_ops;
extern const tv_attn_ops *tv_attn_fast;

#ifdef __cplusplus
}
#endif
